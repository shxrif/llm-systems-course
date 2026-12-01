// Lesson 10.14, "Capstone: ship a fine-tuned model": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-capstone-ship-fine/ (README.txt says how each was saved).
// tests/check-t10-capstone-ship-fine.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 10: one made-up job (sort support tickets; bar = 0.85 right), Qwen3-8B as the open model, one H100.
// Every score, set size, traffic figure and drift in this lesson is made up and seeded. Nothing here ran on a GPU and nothing ran through vLLM.
import { MODEL, adapterParams, RUN } from '../t8-lora/math.js';
import { bigStep, CTX, G, VERSION as VLLM_VERSION } from '../specdec/math.js';

export const CHECKED = '1 Dec 2026';
export const VERSION = VLLM_VERSION;
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pts = (x, d = 0) => (x * 100).toFixed(d);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMs = (s) => `${(s * 1000).toFixed(2)} ms`;
export const fmtUs = (s) => `${(s * 1e6).toFixed(1)} µs`;
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- quotes: [text, path under sources/] ----
const D = 't10-capstone-ship-fine/';
const PB = D + 'smol-training-playbook.txt', ER = D + 'arxiv-2411.00640.txt', VL = D + 'vllm-v0.34.0-docs-features-lora.md', VC = D + 'vllm-v0.34.0-vllm-config-lora.py';
const LP = D + 'arxiv-2106.09685.txt', MC = D + 'hubdocs-model-cards.md', CR = D + 'canarying-releases.txt', SF = D + 'trl-v1.19.0-docs-sft_trainer.md', HW = D + 'nvidia-h100.txt';
export const Q = {
  firstFind: ['you should essentially first find out if there’s an existing model that you can either prompt or fine-tune to do the job', PB],
  evalsFirst: ['The very first step in post-training—just like in pretraining—is to decide on the right set of evals.', PB],
  worksWell: ['aiming for a model that “works well” is a better goal than chasing abstract benchmarks', PB],
  seBern: ['\\mathrm{SE}_{\\rm Bernoulli}=\\sqrt{\\bar{s}(1-\\bar{s})/n}', ER],
  ci95: ['A 95% confidence interval may be computed from such a table as', ER],
  diffSe: ['\\mathrm{SE}_{A-B}=\\sqrt{\\mathrm{SE}_{A}^{2}+\\mathrm{SE}_{B}^{2}}', ER],
  reportN: ['including the number of questions in each eval, and the standard error of each estimate in parentheses', ER],
  peftConfig: ['peft_config=LoraConfig(),', SF],
  noLatency: ['no additional inference latency', LP],
  loraModules: ['`--lora-modules {name}={path} {name}={path}`', VL],
  modelParam: ['Requests can specify the LoRA adapter as if it were any other model via the `model` request parameter.', VL],
  maxRank: ['max_lora_rank: MaxLoRARanks = 16 """Max LoRA rank."""', VC],
  maxLoras: ['max_loras: int = Field(default=1, ge=1) """Max number of LoRAs in a single batch."""', VC],
  bandwidth: ['GPU Memory Bandwidth 3.35TB/s', HW],
  cardUses: ['its intended uses & potential limitations, including biases and ethical considerations', MC],
  cardParams: ['the training params and experimental info', MC],
  cardData: ['which datasets were used to train your model', MC],
  cardEval: ['the model\'s evaluation results', MC],
  cardRepro: ['Model cards are essential for discoverability, reproducibility, and sharing!', MC],
  canaryDef: ['We define canarying as a partial and time-limited deployment of a change in a service and its evaluation.', CR],
  rollback: ['rollback is a trivial reversal of the router change.', CR],
};
export const say = (k) => Q[k][0];

const GH = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  playbook: { label: 'Hugging Face, The Smol Training Playbook (sections on whether to train and on evals before everything else)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  errorBars: { label: 'Miller (Anthropic), Adding Error Bars to Evals (arXiv 2411.00640): standard errors, intervals, differences between models', url: 'https://arxiv.org/abs/2411.00640' },
  lora: { label: 'Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (arXiv 2106.09685)', url: 'https://arxiv.org/abs/2106.09685' },
  trlSft: { label: 'Hugging Face TRL v1.19.0 docs: SFT Trainer (training an adapter with peft_config)', url: 'https://github.com/huggingface/trl/blob/v1.19.0/docs/source/sft_trainer.md' },
  vllmLora: { label: `vLLM ${VERSION} docs: LoRA adapters (--enable-lora, --lora-modules, the model request parameter)`, url: GH + 'docs/features/lora.md' },
  vllmConfig: { label: `vLLM ${VERSION}, vllm/config/lora.py: max_lora_rank and max_loras defaults`, url: GH + 'vllm/config/lora.py' },
  modelCards: { label: 'Hugging Face Hub docs: Model Cards (what a card should describe)', url: 'https://huggingface.co/docs/hub/model-cards' },
  canary: { label: 'Google, The Site Reliability Workbook, chapter 16: Canarying Releases', url: 'https://sre.google/workbook/canarying-releases/' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column: memory bandwidth)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

// ---- our made-up job and choices (not measurements) ----
export const JOB = { bar: 0.85, base: 0.78, tuned: 0.88, margin: 0.03, held: 400, z: 1.96, conf: 0.95, lucky: 0.86 };   // success bar; prompted open model; the fine-tuned model's hidden true rate; tuned minus bar; held-out set size
export const EVAL = { runs: 2000, seed: 7, widen: 4 };                                      // reruns of the eval; the big set is widen times the sized one
export const LIVE = { before: 0.88, after: 0.78, perDay: 40, window: 7, days: 30, driftDay: 11, runs: 200, seedDrift: 7, seedQuiet: 11 };
export const CANARY = { labelledPerDay: 400, share: 0.1, drop: 0.05, p: 0.88 };
export const GATES = ['evidence', 'train', 'exam', 'serve', 'card', 'watch', 'rollout'];

const se = (p, n) => Math.sqrt((p * (1 - p)) / n);
export const nFor = (p, h) => Math.ceil((JOB.z * JOB.z * p * (1 - p)) / (h * h));
const gen = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; }; };

// One eval: n tickets, each right with chance p. Returns whether the score and its interval's lower end clear the bar.
export function evalRuns(n) {
  const u = gen(EVAL.seed);
  let point = 0, lower = 0, lo = 1, hi = 0;
  for (let r = 0; r < EVAL.runs; r++) {
    let c = 0;
    for (let i = 0; i < n; i++) c += u() < JOB.tuned ? 1 : 0;
    const s = c / n, low = s - JOB.z * se(s, n);
    if (s >= JOB.bar) point++;
    if (low >= JOB.bar) lower++;
    lo = Math.min(lo, s); hi = Math.max(hi, s);
  }
  return { n, point, lower, lo, hi };
}

// Live labelled tickets: LIVE.perDay a day. The alarm fires on the first day whose last-window-days score has its whole interval below the bar.
export function liveRun(u, drift) {
  const per = [];
  for (let d = 1; d <= LIVE.days; d++) {
    const p = drift && d >= LIVE.driftDay ? LIVE.after : LIVE.before;
    let c = 0;
    for (let i = 0; i < LIVE.perDay; i++) c += u() < p ? 1 : 0;
    per.push(c);
    if (d >= LIVE.window) {
      const n = LIVE.window * LIVE.perDay, s = per.slice(-LIVE.window).reduce((a, b) => a + b, 0) / n;
      if (s + JOB.z * se(s, n) < JOB.bar) return d;
    }
  }
  return 0;
}
export function liveRuns() {
  const ud = gen(LIVE.seedDrift), uq = gen(LIVE.seedQuiet);
  const drifted = Array.from({ length: LIVE.runs }, () => liveRun(ud, true));
  const quiet = Array.from({ length: LIVE.runs }, () => liveRun(uq, false));
  const fired = drifted.filter((d) => d > 0).sort((a, b) => a - b);
  return { first: drifted[0], median: fired[Math.floor(fired.length / 2)], earliest: fired[0], latest: fired[fired.length - 1], missed: LIVE.runs - fired.length, falseAlarms: quiet.filter((d) => d > 0).length };
}

// Days of labelled traffic until a canary with CANARY.share of the tickets can show a CANARY.drop gap (interval half-width no wider than the gap).
export function canaryDays() {
  const nc = CANARY.labelledPerDay * CANARY.share, nk = CANARY.labelledPerDay - nc;
  for (let d = 1; d < 1000; d++) {
    const half = JOB.z * Math.sqrt(CANARY.p * (1 - CANARY.p) * (1 / (nc * d) + 1 / (nk * d)));
    if (half <= CANARY.drop) return { days: d, nc, nk, half, canaryTickets: nc * d, controlTickets: nk * d };
  }
  return null;
}

let memo = null;
export function story() {
  if (memo) return memo;
  const baseSe = se(JOB.base, JOB.held), baseHi = JOB.base + JOB.z * baseSe, baseLo = JOB.base - JOB.z * baseSe;
  const na = adapterParams(RUN.rank), adapterBytes = na * 2, gpu = G.bytes;
  const floor = bigStep(1).s, extra = adapterBytes / (parseFloat(G.bandwidthTBs) * 1e12);
  const sized = nFor(JOB.tuned, JOB.margin), big = sized * EVAL.widen;
  const e = [evalRuns(JOB.held), evalRuns(sized), evalRuns(big)];
  const seLucky = se(JOB.lucky, JOB.held), seHeld = se(JOB.tuned, JOB.held), seSized = se(JOB.tuned, sized), seBig = se(JOB.tuned, big);
  const live = liveRuns(), can = canaryDays();
  return (memo = {
    baseSe, baseHi, baseLo, baseShort: JOB.bar - baseHi,
    layers: MODEL.layers, na, adapterBytes, baseBytes: MODEL.weightBytes, share: adapterBytes / MODEL.weightBytes, gpu, free: gpu - MODEL.weightBytes - adapterBytes,
    floor, extra, extraShare: extra / floor, rank: RUN.rank, rankDefault: 16,
    sized, big, e, seHeld, seSized, seBig, seLucky, lowerLucky: JOB.lucky - JOB.z * seLucky, lowerHeld: JOB.tuned - JOB.z * seHeld, lowerSized: JOB.tuned - JOB.z * seSized, lowerBig: JOB.tuned - JOB.z * seBig,
    live, can, windowN: LIVE.window * LIVE.perDay,
    canaryDaysTotal: can.days, perDayCanary: can.nc,
  });
}

export const EXPR = {
  se: 'standard error = √(score × (1 − score) ÷ n)',
  gate: 'ship only if the lower end of the 95% interval is at or above the bar',
  size: 'n = 1.96² × score × (1 − score) ÷ (score − bar)²',
  alarm: 'alarm when the upper end of the recent interval is below the bar',
  canary: 'interval half-width = 1.96 × √(p × (1 − p) × (1 ÷ n_canary + 1 ÷ n_control))',
  adapter: 'adapter numbers = layers × Σ rank × (in + out)',
};
export const CMD = {
  serve: 'vllm serve Qwen/Qwen3-8B --enable-lora --lora-modules tickets=./tickets-adapter',
  call: '"model": "tickets"',
  rank: '--max-lora-rank',
  train: 'SFTTrainer(..., peft_config=LoraConfig(r=16))',
  load: '/v1/load_lora_adapter',
};

export const WORK = {
  lead: 'Use this when you have been asked to fine-tune an open model for one job and put it in front of real users, and you want each step to leave evidence a reviewer can check.',
  rows: [
    { want: 'Show that fine-tuning is needed.', do: 'Score the prompted open model on a held-out set, with the number of examples and its interval, and compare the upper end with the bar.', check: 'A colleague can rerun it from your note and gets the same interval.' },
    { want: 'Fix the exam before training.', do: 'Write the held-out set, its size and the pass rule (the lower end of the interval at or above the bar) in a file before the first training run. Search the training data for every held-out example.', check: 'The search finds no held-out ticket in the training files.' },
    { want: 'Prove the serving path, not only the weights.', do: 'Load the adapter in the server, send the held-out set through the HTTP endpoint with the adapter name as the model, and score the replies.', check: 'The endpoint score matches the offline score within the interval.' },
    { want: 'Write the card.', do: 'Fill in intended use and limits, training settings, datasets and evaluation results with set sizes and intervals. Name the base model and its version.', check: 'Someone who did not train the model can say what it must not be used for.' },
    { want: 'Plan the watch and the exit before launch.', do: 'Choose the window, the alarm rule and the rollback step. Work out how many labelled tickets a canary needs to show the smallest drop you care about.', check: 'You can say how many days the canary must run before its result means anything.' },
  ],
};

export const DEEPER = [
  { title: 'Adding Error Bars to Evals', url: SOURCES.errorBars.url, why: 'Where the standard error of a score and the interval around it come from, and how to compare two models fairly.' },
  { title: 'vLLM: LoRA adapters', url: SOURCES.vllmLora.url, why: 'Starting a server with an adapter, naming it in a request, and loading or unloading adapters while the server runs.' },
  { title: 'The SRE Workbook: canarying releases', url: SOURCES.canary.url, why: 'A worked example of sending a small share of traffic to a change and judging it against the rest.' },
  { title: 'Hugging Face model cards', url: SOURCES.modelCards.url, why: 'What a model card should say and how the metadata at the top is used.' },
];

export function quiz() {
  const s = story(), [a, b, c] = s.e;
  return [
    { q: `Your fine-tuned model scores ${pct(JOB.lucky, 0)} on ${fmtInt(JOB.held)} held-out tickets and the bar is ${pct(JOB.bar, 0)}. Do you ship?`,
      a: `Not on that alone. Our rule is that the lower end of the 95% interval must reach the bar. At ${pct(JOB.lucky, 0)} on ${fmtInt(JOB.held)} tickets the standard error is ${pct(s.seLucky, 2)} and the lower end ${pct(s.lowerLucky, 1)}, below the bar (our arithmetic). Our toy shows the same trap for a model whose true rate is ${pct(JOB.tuned, 0)}: ${fmtInt(a.point)} of ${fmtInt(EVAL.runs)} reruns had a score at or above the bar, but only ${fmtInt(a.lower)} had a lower end that cleared it.` },
    { q: `How many held-out tickets does the pass rule need if the model's true rate is ${pct(JOB.tuned, 0)}, and what does that size buy?`,
      a: `Our formula gives ${fmtInt(s.sized)} (${EXPR.size}). Sized exactly to the margin, ${fmtInt(b.lower)} of ${fmtInt(EVAL.runs)} toy reruns passed. With ${fmtInt(s.big)} tickets, ${fmtInt(c.lower)} passed.` },
    { q: 'The adapter is a small file. Why does serving it still need a test of the endpoint?',
      a: `Because the file is only one part of the path: the server must load it at the right rank, the request must name it, and the replies must be scored. The adapter is ${fmtMB(s.adapterBytes)}, ${pct(s.share, 2)} of the base weights, and vLLM ${VERSION} defaults to a maximum rank of ${s.rankDefault}; ours is ${s.rank}, so the default fits, but a larger rank needs the ${CMD.rank} flag (our reading of the config).` },
    { q: `Live labelled accuracy falls from ${pct(LIVE.before, 0)} to ${pct(LIVE.after, 0)} on day ${LIVE.driftDay}. When does our alarm fire?`,
      a: `In the first toy run, on day ${s.live.first}. Across ${fmtInt(LIVE.runs)} drifted runs it fired between day ${s.live.earliest} and day ${s.live.latest}, median day ${s.live.median}, and missed ${fmtInt(s.live.missed)}. In ${fmtInt(LIVE.runs)} runs with no drift it fired falsely ${fmtInt(s.live.falseAlarms)} times. The alarm waits for a full window of evidence, so it is slow by design (our toy).` },
    { q: `A canary takes ${pct(CANARY.share, 0)} of tickets and ${fmtInt(CANARY.labelledPerDay)} tickets a day get a label. How long to show a ${pct(CANARY.drop, 0)} drop?`,
      a: `${s.can.days} days, with ${fmtInt(s.can.canaryTickets)} labelled canary tickets against ${fmtInt(s.can.controlTickets)} control tickets (${EXPR.canary}, our arithmetic). Shorter than that, the interval is wider than the drop you are looking for.` },
  ];
}
