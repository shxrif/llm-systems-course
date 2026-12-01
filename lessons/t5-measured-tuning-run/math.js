// Lesson 5.52, "A measured tuning run": the single source of truth for every fact and number.
// The measurements are ours: one Apple M1 Pro, llama.cpp b12359, Qwen3.5-0.8B Q4_0, made on 25 Nov 2026 by sources/handson/measure518c.py.
// Nothing was run for this lesson; tests/check-t5-measured-tuning-run.mjs reads the saved JSON files and gets every number again.
import { fmtInt } from '../chunking/math.js';
import { floors, BATCH as H100_CHATS } from '../t5-clocks-request/math.js';
import { RUNS, ENGINE, MODEL, MACHINE, SLOTS } from '../run-engine/math.js';

export { fmtInt, ENGINE, MODEL, MACHINE, SLOTS, H100_CHATS };
export const CHECKED = '27 Nov 2026';
export const RUN_DATE = '25 Nov 2026';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the raw rounds, copied from the saved files (the test compares them) -------------------------------------------------
// total tokens per second for all requests together, one value per round; wall seconds; llama_decode calls (engine steps)
export const FILES = { c: 'handson/run-c-ctx16k/concurrency.json', a: 'handson/run-a-defaults/concurrency.json' };
export const N = [1, 2, 4, 8];
export const C = {
  total: { 1: [56.0, 82.5, 76.9, 68.5, 55.3], 2: [68.4, 125.0, 109.4, 118.6, 131.7], 4: [146.0, 183.0, 179.3, 179.3, 212.6], 8: [181.4, 170.3, 176.0, 144.5, 184.5] },
  wall: { 1: [2.28, 1.55, 1.66, 1.87, 2.32], 2: [3.74, 2.05, 2.34, 2.16, 1.94], 4: [3.51, 2.80, 2.86, 2.86, 2.41], 8: [5.64, 6.01, 5.82, 7.09, 5.55] },
  calls: { 1: [129, 128, 129, 129, 129], 2: [129, 129, 129, 129, 129], 4: [130, 129, 129, 129, 129], 8: [258, 259, 258, 258, 259] },
};
export const A = { total: { 1: [27.9, 71.9, 90.6], 2: [59.5, 102.0, 140.2], 4: [183.2, 213.7, 188.3], 8: [155.5, 107.3, 195.4] } };
export const REQ = { tokens: 128, rounds: 5, warm: 1 };            // each request asks for 128 tokens; five timed rounds after one warm-up pass

// ---- hardware and weights (published or from our files) --------------------------------------------------------------------
export const BANDWIDTH = 200e9;                 // bytes/s, Apple: "up to 200GB/s" for M1 Pro (a peak, not what a program gets)
export const WEIGHT_BYTES = 563036064;          // the Q4_0 file (INSTALL.md); it also holds the embedding table
export const NOISE = 0.2;                       // the spread we saw at one request: 55.3 to 82.5 around the median 68.5 is about plus or minus 20%
export const SIM = { trials: 4000, rounds: 5, seed: 11 };

export const median = (xs) => { const s = [...xs].sort((u, v) => u - v), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const lo = (xs) => Math.min(...xs), hi = (xs) => Math.max(...xs);

// Fake rounds: the true value times a random factor in [1 - NOISE, 1 + NOISE]. Used to ask how often two sets of five rounds
// look different when we know whether they are.
export function simulate(ratios) {
  let x = SIM.seed;
  const draw = (base) => { x = (x * RNG.mul) % RNG.mod; return base * (1 + NOISE * (2 * (x / RNG.mod) - 1)); };
  const out = [];
  for (const ratio of ratios) {
    let apart = 0;
    for (let t = 0; t < SIM.trials; t++) {
      const a = Array.from({ length: SIM.rounds }, () => draw(1)), b = Array.from({ length: SIM.rounds }, () => draw(ratio));
      if (lo(b) > hi(a)) apart++;
    }
    out.push({ ratio, apart, share: apart / SIM.trials });
  }
  return out;
}

let memo = null;
export function story() {
  if (memo) return memo;
  const row = (n) => {
    const t = C.total[n], w = median(C.wall[n]), k = median(C.calls[n]);
    return { n, med: median(t), lo: lo(t), hi: hi(t), wall: w, calls: k, stepMs: (w / k) * 1000 };
  };
  const rows = Object.fromEntries(N.map((n) => [n, row(n)]));
  const one = rows[1], two = rows[2], four = rows[4], eight = rows[8];
  // the step model: step(n) = fixed + per * n, fitted on n = 1 and n = 4, then asked about n = 2 and n = 8
  const per = (four.stepMs - one.stepMs) / 3, fixed = one.stepMs - per;
  const predTwo = fixed + 2 * per;
  const predEight = (8 * REQ.tokens) / (2 * four.calls * (four.stepMs / 1000));   // two rounds of four, each at the n = 4 step
  const floorMs = (WEIGHT_BYTES / BANDWIDTH) * 1000;
  const A1 = { med: median(A.total[1]), lo: lo(A.total[1]), hi: hi(A.total[1]) }, A4 = { med: median(A.total[4]), lo: lo(A.total[4]), hi: hi(A.total[4]) };
  const f = floors();
  const overlap = (p, q) => p.lo <= q.hi && q.lo <= p.hi;
  memo = {
    rows, one, two, four, eight,
    gain4: four.med / one.med, linearShare: four.med / one.med / 4, worstGain: four.lo / one.hi, gain8: eight.med / four.med,
    stepGrowth: four.stepMs / one.stepMs, per, fixed, predTwo, predEight, predEightGap: eight.med - predEight,
    floorMs, overFloor: one.stepMs / floorMs, floorShare: floorMs / one.stepMs,
    separate: four.lo > one.hi, eightOverlaps4: overlap(eight, four),
    A1, A4, aOverlap1: overlap(A1, one), aOverlap4: overlap(A4, four),
    memBig: RUNS.defaults.plan.total, memSmall: RUNS.small.plan.total, memCut: RUNS.defaults.plan.total / RUNS.small.plan.total,
    h100: { step: f.step.s * 1000, stepB: f.stepB.s * 1000, gain: f.sumGain, share: f.sumGain / H100_CHATS, chats: H100_CHATS },
    sim: simulate([1, 1.2, four.med / one.med]),
  };
  return memo;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const ms1 = (x) => `${x.toFixed(1)} ms`;
export const ms2 = (x) => `${x.toFixed(2)} ms`;
export const tps = (x) => `${x.toFixed(1)} tok/s`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const range = (r) => `${r.lo.toFixed(1)} to ${r.hi.toFixed(1)}`;
export const FORMULA = { step: 'step time = fixed part + per-request part × requests', floor: 'weight bytes ÷ memory bandwidth' };
export const EXPR = {
  floor: `${fmtInt(WEIGHT_BYTES)} bytes ÷ 200 GB/s`,
  step: 'wall time ÷ engine steps',
};
export const CMD = {
  start: `llama-server -m Qwen3.5-0.8B-Q4_0.gguf --metrics -c 16384 -lv 4`,
  parallel: '-np',
  ctx: '-c',
  bench: 'llama-bench',
  reps: '-r',
  script: 'sources/handson/measure518c.py',
  defaults: 'llama-server -m Qwen3.5-0.8B-Q4_0.gguf --metrics',
};

// ---- quotes: [text, file under sources/] --------------------------------------------------------------------------------------
const H = 'handson/';
export const Q = {
  apple: ['M1 Pro offers up to 200GB/s of memory bandwidth', 'local/apple-newsroom-2021-m1-pro-max.txt'],
  weights: ['563,036,064 bytes', H + 'INSTALL.md'],
  cpu: ['"machdep.cpu.brand_string": "Apple M1 Pro"', H + 'run-c-ctx16k/machine.json'],
  otherApps: ['Other apps were open on the Mac (Chrome, Claude), so speeds vary by run.', H + 'INSTALL.md'],
  runC: ['llama-server -m Qwen3.5-0.8B-Q4_0.gguf --metrics -c 16384 -lv 4', H + 'INSTALL.md'],
  runA: ['llama-server -m Qwen3.5-0.8B-Q4_0.gguf --metrics` (defaults)', H + 'INSTALL.md'],
  ask: ["'max_tokens': 128, 'temperature': 0, 'ignore_eos': True", H + 'measure518c.py'],
  rounds: ['for rnd in range(5):', H + 'measure518c.py'],
  warm: ['warm = [batch(n) for n in [1, 2, 4, 8]]', H + 'measure518c.py'],
  decode: ['# HELP llamacpp:n_decode_total Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding', H + 'run-c-ctx16k/curl-metrics.txt'],
  slots: ["initializing, n_slots = 4, n_ctx_slot = 16384, kv_unified = 'true'", H + 'run-c-ctx16k.log'],
  npFlag: ['number of server slots (default: -1, -1 = auto)', 'engines/llama.cpp-v1.0.0-tools-server-README.md'],
  ctxFlag: ['size of the prompt context (default: 0, 0 = loaded from model)', 'engines/llama.cpp-v1.0.0-tools-server-README.md'],
  reps: ['number of times to repeat each test (default: 5)', 'local/llama.cpp-tools-llama-bench-README.md'],
};
export const say = (k) => Q[k][0];

const LB = 'https://github.com/ggml-org/llama.cpp/blob/';
export const SOURCES = {
  apple: { label: 'Apple newsroom, Oct 2021: M1 Pro and M1 Max (memory bandwidth)', url: 'https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/' },
  server: { label: 'llama.cpp v1.0.0 server README (flags -np and -c, the /metrics page)', url: LB + 'v1.0.0/tools/server/README.md' },
  bench: { label: 'llama.cpp llama-bench README (commit fa9f928f)', url: LB + 'fa9f928f25a5fc765c7d0d1c7deb64e8f1a762a4/tools/llama-bench/README.md' },
  release: { label: 'llama.cpp build b12359 (v1.0.0), the macOS arm64 download we ran', url: 'https://github.com/ggml-org/llama.cpp/releases/tag/b12359' },
  model: { label: 'Qwen3.5-0.8B GGUF files by ggml-org on Hugging Face', url: 'https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF' },
};

export const WORK = {
  lead: 'Use this when you are about to change a setting on a serving engine and want to know whether it helped.',
  rows: [
    { want: 'Know what you are measuring before you change anything.', do: 'Write down one number (for example tokens per second for all requests together), the machine, the engine build, the model file and the exact command.', check: 'Someone else can repeat the run from your page alone.' },
    { want: 'Get a baseline you can trust.', do: 'Run one warm-up pass, then at least five timed rounds with the same request, and keep every round, not only the average.', check: 'Report the median and the lowest and highest round. A change smaller than that spread is not yet a finding.' },
    { want: 'Find the bottleneck before choosing a knob.', do: 'Compute the floor from the weights and the memory bandwidth, divide the measured step by it, and read the engine counters (steps, slots in use).', check: 'If the step is far above the floor, weight reading is not what fills it, so a knob that only saves weight reads will not help.' },
    { want: 'Change one knob.', do: 'Keep the server, flags, prompt and length fixed and change one thing, then repeat the same rounds.', check: 'If two things changed, say so and do not credit either one.' },
    { want: 'Say what you could not tell.', do: 'List what you did not measure (other processes, a profiler trace, the next knob) beside the result.', check: 'Every claim in the write-up names the run that backs it.' },
  ],
};
export const DEEPER = [
  { title: 'llama.cpp llama-bench README', url: SOURCES.bench.url, why: 'The engine\'s own benchmark tool: repeats each test and reports the average and the standard deviation, the habit this lesson teaches by hand.' },
  { title: 'llama.cpp server README', url: SOURCES.server.url, why: 'Every flag the run used and the /metrics counters read from it.' },
  { title: 'Apple newsroom: the Pro and Max chips', url: SOURCES.apple.url, why: 'Where the memory bandwidth in our floor comes from, and the word "up to" that makes it a ceiling.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `Five rounds with one request gave ${range(s.one)} tokens per second. Why not just run it once?`,
      a: `One round can land anywhere in that spread, so a single run at one request could say ${f1(s.one.lo)} or ${f1(s.one.hi)}. The median of ${REQ.rounds} rounds is ${tps(s.one.med)} and the spread tells you how big a change must be to count.` },
    { q: `At one request a step took ${ms1(s.one.stepMs)} and the weight-reading floor is ${ms2(s.floorMs)}. What does the gap tell you?`,
      a: `The step is ${times(s.overFloor, 1)} the floor, so reading weights is not what fills it (our reading; we did not profile). A knob that only makes weight reads cheaper, such as a smaller file, would be a poor first try here.` },
    { q: `Going from one request to ${SLOTS} gave ${times(s.gain4)} more tokens per second, not ${times(SLOTS, 0)}. Why is that still a believable gain?`,
      a: `The ranges do not touch: the lowest ${SLOTS}-request round (${f1(s.four.lo)}) is above the highest one-request round (${f1(s.one.hi)}), so even the worst pairing is ${times(s.worstGain)}.` },
    { q: `Eight requests went to a server with ${SLOTS} slots and gave no gain over ${SLOTS}. What did the counters show?`,
      a: `${fmtInt(s.eight.calls)} engine steps instead of ${fmtInt(s.four.calls)}: two rounds of ${SLOTS}. The median ${tps(s.eight.med)} sits inside the ${SLOTS}-request range. The slot count (${CMD.parallel}) is the next knob; we did not run it.` },
    { q: `The ${fmtInt(s.memBig)} MiB to ${fmtInt(s.memSmall)} MiB memory plan from -c did not show up in speed. Can you say -c does nothing to speed?`,
      a: `No. The two servers also differed in logging (-lv) and were run at different times with other apps open, and the ranges overlap. The honest line is: no difference seen, but more than one thing changed, so no claim.` },
  ];
}
