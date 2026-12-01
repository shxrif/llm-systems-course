// Lesson 7.16, "Capstone: plan and price a run": the single source of truth for every fact and number.
// Facts: earlier saved files named in sources/t7-capstone-plan-price/README.txt (nothing new was needed).
// tests/check-t7-capstone-plan-price.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 7: one assumed pot of money, planned and priced step by step with the helpers of lessons 7.3, 7.5, 7.9 and 7.10.
import { fmtInt, SIX, RATIO, FIT, loss, nOpt, Q as Q75 } from '../t7-chinchilla/math.js';
import { PEAK_H100, ASSUME as A79, Q as Q79 } from '../t7-flops-dollars/math.js';
import { story as story710, WATCH, PILOT, Q as Q710 } from '../t7-planning-budget/math.js';
import { story as story73, STUDY, Q as Q73 } from '../t7-wrong-can-forecast/math.js';
import { Q as Q31, H100 as DS } from '../t3-reading-gpu-datasheet/math.js';
import { Q as Q3m } from '../t3-mfu/math.js';

export { fmtInt, SIX, RATIO, WATCH, PILOT };
export const CHECKED = '1 Dec 2026';

// ---- quotes: [text, path under sources/] (reused from the lessons that saved them) -----------------------------------------------
export const Q = {
  bf16Row: Q31.bf16Row, star: Q31.star,
  l3Mfu: Q3m.l3Mfu, l3Eff: Q79.l3Eff,
  sixND: Q75.sixND, equal: Q75.equal,
  plan: Q710.plan, notLoss: Q710.notLoss,
  hoffUncertain: Q73.hoffUncertain, besWide: Q73.besWide,
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column, footnote "with sparsity")', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), the MFU and effective-training-time text', url: 'https://arxiv.org/abs/2407.21783' },
  playbook: { label: 'Hugging Face, The Smol Training Playbook (live page, no version shown)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  besiroglu: { label: 'Besiroglu et al., Chinchilla Scaling: A replication attempt (arXiv 2404.10102)', url: 'https://arxiv.org/abs/2404.10102' },
};

// ---- our assumptions (labelled as ours in the lesson; none is a quote or a measurement) -----------------------------------------
export const PLAN = {
  dollars: 200000,          // the pot: our round example (the same 100,000 GPU-hours as lesson 7.10's example, at the placeholder price)
  rate: A79.rate,           // dollars per GPU-hour: lesson 7.9's placeholder, not a provider's price
  mfu: A79.mid,             // lesson 7.9's middle MFU, inside the range Llama 3 reports
  eff: A79.eff,             // useful share of elapsed time, lesson 7.9
  weeks: 8,                 // the time we can wait
  node: 8,                  // GPUs per node: we book whole nodes
  pilots: 20,               // how many baseline pilots (lesson 7.10's recipe) we expect to run
  hoursWeek: 168,
  mfuLadder: [0.3, 0.4, 0.5],
};
export const TOY = { mfu: [0.3, 0.5], eff: [0.85, 0.95], draws: 1000, seed: 7 };     // our ranges for the two unknowns; the price is fixed by contract
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const PCTL = { lo: 10, hi: 90 };                   // the percentiles we report

const sizeOf = (C) => { const n = Math.sqrt(C / (SIX * RATIO)); return { C, n, d: RATIO * n, loss: loss(n, RATIO * n) }; };
const flopsOf = (hours, mfu, eff) => hours * 3600 * PEAK_H100 * mfu * eff;

// the spread of the main run's GPU-hours when MFU and the useful share are unknown inside our ranges
export function toy(C) {
  let x = TOY.seed; const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const out = [];
  for (let i = 0; i < TOY.draws; i++) {
    const m = TOY.mfu[0] + (TOY.mfu[1] - TOY.mfu[0]) * u(), e = TOY.eff[0] + (TOY.eff[1] - TOY.eff[0]) * u();
    out.push(C / (PEAK_H100 * m * e) / 3600);
  }
  const s = out.sort((a, b) => a - b);
  return { p10: s[Math.floor(TOY.draws * PCTL.lo / 100)], median: s[TOY.draws >> 1], p90: s[Math.floor(TOY.draws * PCTL.hi / 100)] };
}

let memo = null;
export function story() {
  if (memo) return memo;
  const b = story710(), f = story73(), P = PLAN;
  const pot = P.dollars / P.rate, share = b.rows[0].share, main = pot * share, side = pot - main;
  const perGpu = PEAK_H100 * P.mfu, C = flopsOf(main, P.mfu, P.eff);
  const rule = sizeOf(C);
  const nF = nOpt(C), dF = C / (SIX * nF), fit = { n: nF, d: dF, loss: loss(nF, dF), ratio: dF / nF };
  const wide = f.designs[1], bandPct = wide.hwPct, shapePct = wide.shapePct;
  const t = toy(C), plain = C / (perGpu * P.eff) / 3600;       // the same as `main`; kept to show the sum closes
  const C90 = C * (main / t.p90), safe = sizeOf(C90);
  const ladder = P.mfuLadder.map((m) => ({ mfu: m, ...sizeOf(flopsOf(main, m, P.eff)) }));
  ladder.forEach((r) => { r.nRatio = r.n / rule.n; r.dLoss = r.loss - rule.loss; });
  const pilotsHours = P.pilots * b.pilot.hours, left = side - pilotsHours, restartAt = left / main;
  const gpusExact = main / (P.weeks * P.hoursWeek), gpus = Math.ceil(gpusExact / P.node) * P.node, weeks = main / gpus / P.hoursWeek;
  const tokPerGpu = perGpu / (SIX * rule.n);
  return {
    pot, share, main, side, perGpu, C, plain, noisePct: f.sd, level: STUDY.level, rule, fit, bandPct, shapePct, band: { lo: rule.loss * (1 - bandPct / 100), hi: rule.loss * (1 + bandPct / 100) },
    fitVsRule: { sizeGap: rule.n / fit.n, dLoss: fit.loss - rule.loss, nRatio: fit.n / rule.n, pctOfBand: Math.abs(fit.loss - rule.loss) / (rule.loss * bandPct / 100) },
    toy: t, spread: t.p90 / t.median, over: t.p90 / main - 1, safe: { ...safe, cut: 1 - C90 / C, dLoss: safe.loss - rule.loss, nRatio: safe.n / rule.n, pctOfBand: (safe.loss - rule.loss) / (rule.loss * bandPct / 100) },
    ladder, pilot: { hours: b.pilot.hours, total: pilotsHours, left, restartAt },
    sched: { gpusExact, gpus, nodes: gpus / P.node, weeks, tokPerGpu, tokPerGpuHour: tokPerGpu * 3600 },
    dollarsMain: main * P.rate, dollarsSide: side * P.rate, watch: b.watch,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const sci = (x) => { const e = Math.floor(Math.log10(x)); return `${(x / Math.pow(10, e)).toFixed(2)}e${e}`; };
export const fmtCount = (n) => (n >= 1e12 ? `${+(n / 1e12).toFixed(2)} trillion` : n >= 1e9 ? `${+(n / 1e9).toFixed(1)} billion` : `${+(n / 1e6).toFixed(0)} million`);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pc = (x, d = 1) => `${x.toFixed(d)}%`;          // x already in percent
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const gph = (x) => `${fmtInt(x)} GPU-hours`;
export const usd = (x) => `$${fmtInt(x)}`;

export const FORMULA = {
  hours: 'GPU-hours = dollars ÷ price per GPU-hour',
  flops: 'FLOPs = GPU-hours × 3,600 × peak × MFU × useful share',
  six: 'C = 6 × N × D',
  rule: 'N = √(C ÷ 120), D = 20 × N',
  gpus: 'GPUs = GPU-hours ÷ (weeks × hours in a week)',
  safe: 'plan the FLOPs so that the high-end GPU-hours equal the main-run budget',
  chain: 'dollars → GPU-hours → FLOPs → N and D → loss, with a band at every arrow',
};
const s0 = story();
export const EXPR = {
  hours: `${usd(PLAN.dollars)} ÷ $${PLAN.rate.toFixed(2)} = ${fmtInt(s0.pot)} GPU-hours`,
  peak: `${fmtInt(DS.bf16s)} ÷ ${DS.sparsityFactor} = ${PEAK_H100 / 1e12} TFLOP/s`,
  flops: `${fmtInt(s0.main)} h × 3,600 s × ${PEAK_H100 / 1e12} TFLOP/s × ${PLAN.mfu} × ${PLAN.eff} = ${sci(s0.C)} FLOPs`,
  gpus: `${fmtInt(s0.main)} ÷ (${PLAN.weeks} × ${PLAN.hoursWeek}) = ${s0.sched.gpusExact.toFixed(1)}`,
};
export const CMD = { run: '~/.local/bin/python3.13 -I lessons/t7-capstone-plan-price/t7-capstone-plan-price.py' };

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), P = PLAN, t = s.toy, out = [];
  out.push(`pot: ${usd(P.dollars)} at $${P.rate.toFixed(2)} per GPU-hour = ${fmtInt(s.pot)} GPU-hours; main run ${fmtInt(s.main)} (${pct(s.share)}), side work ${fmtInt(s.side)}`);
  out.push(`main run: ${s.C.toExponential(2)} FLOPs at ${s.perGpu / 1e12} TFLOP/s per GPU (peak ${PEAK_H100 / 1e12} x MFU ${P.mfu}) and ${pct(P.eff, 0)} useful time`);
  out.push(`rule of ${RATIO}: ${(s.rule.n / 1e9).toFixed(1)} billion parameters, ${(s.rule.d / 1e9).toFixed(0)} billion tokens, loss ${s.rule.loss.toFixed(3)}`);
  out.push(`fitted optimum: ${(s.fit.n / 1e9).toFixed(1)} billion parameters, ${(s.fit.d / 1e9).toFixed(0)} billion tokens (${s.fit.ratio.toFixed(1)} per parameter), loss ${s.fit.loss.toFixed(3)}`);
  out.push(`${TOY.draws} draws of MFU and useful time: GPU-hours p${PCTL.lo} ${fmtInt(t.p10)}, median ${fmtInt(t.median)}, p${PCTL.hi} ${fmtInt(t.p90)}`);
  out.push(`planned for the p${PCTL.hi}: ${s.safe.C.toExponential(2)} FLOPs (${pct(s.safe.cut)} fewer), ${(s.safe.n / 1e9).toFixed(1)} billion parameters, loss ${s.safe.loss.toFixed(3)}, +${s.safe.dLoss.toFixed(3)}`);
  for (const r of s.ladder) out.push(`MFU ${(r.mfu * 100).toFixed(0)}%: ${(r.n / 1e9).toFixed(1)} billion parameters, ${(r.d / 1e9).toFixed(0)} billion tokens, loss ${r.loss.toFixed(3)}, ${r.dLoss >= 0 ? '+' : ''}${r.dLoss.toFixed(3)}`);
  out.push(`${P.pilots} pilots x ${s.pilot.hours.toFixed(1)} = ${fmtInt(s.pilot.total)} GPU-hours; left in the side work ${fmtInt(s.pilot.left)}, a restart is affordable up to ${pct(s.pilot.restartAt)} of the main run`);
  out.push(`${P.weeks} weeks: ${s.sched.gpusExact.toFixed(1)} GPUs, book ${s.sched.gpus} (${s.sched.nodes} nodes of ${P.node}), finishes in ${s.sched.weeks.toFixed(2)} weeks; ${fmtInt(s.sched.tokPerGpu)} tokens per second per GPU at ${P.mfu} MFU`);
  return out;
}

export const WORK = {
  lead: 'Use this when you must turn a budget into a written plan with a size, a price, a date and the rules for stopping.',
  rows: [
    { want: 'Turn money into a model size.', do: 'Divide dollars by the price per GPU-hour, take the main-run share, convert GPU-hours to FLOPs with the dense peak, MFU and useful share, then solve for parameters and tokens.', check: 'Run the same chain with a second MFU and compare the sizes; write both in the plan.' },
    { want: 'Say how wrong the plan can be.', do: 'Put a band on the loss forecast from your pilots and a spread on the GPU-hours from your MFU and useful-share ranges.', check: 'Any choice that moves the loss by less than the band cannot be told apart by the forecast.' },
    { want: 'Decide how much to risk.', do: 'Size the run so that a bad but plausible draw, such as the ninetieth percentile, still fits the main-run budget.', check: 'State what that safety costs in loss; if it is far under the band, take it.' },
    { want: 'Write the go and no-go rules.', do: 'Before launch, set a speed gate from a pilot, a reserve limit for restarts, and checks against a forecast and a reference run at every checkpoint.', check: 'Each rule must name its threshold, what it cannot see, and who acts when it fires.' },
  ],
};
export const DEEPER = [
  { title: 'Hoffmann et al., Training Compute-Optimal Large Language Models', url: SOURCES.hoffmann.url, why: 'The source of the rule of six FLOPs per parameter per token and of the fitted loss surface this plan uses for sizes and for the forecast.' },
  { title: 'The Smol Training Playbook', url: SOURCES.playbook.url, why: 'A real team shows its sizing sum, its GPU-hours split and the bug that forced a restart.' },
  { title: 'Besiroglu et al., a replication attempt of Chinchilla scaling', url: SOURCES.besiroglu.url, why: 'Shows how much wider an honest band on the fitted law can be than the original paper reported.' },
];

export function quiz() {
  const s = story(), P = PLAN, w = s.watch;
  return [
    { q: `A pot is ${usd(P.dollars)} at ${usd(P.rate)}.00 per GPU-hour, and ${pct(s.share)} goes to the main run. How many GPU-hours is the main run?`,
      a: `${EXPR.hours}, then ${pct(s.share)} of that: ${fmtInt(s.main)} GPU-hours (our arithmetic; the price is a placeholder and the share is SmolLM3's, from lesson 7.10).` },
    { q: `At MFU ${P.mfu} and ${pct(P.eff, 0)} useful time on H100 SXM, how many FLOPs does the main run buy, and what size does the rule of ${RATIO} give?`,
      a: `${EXPR.flops}. Then ${FORMULA.rule}: about ${fmtCount(s.rule.n)} parameters and ${fmtCount(s.rule.d)} tokens (our arithmetic).` },
    { q: 'The fitted law and the rule of 20 pick different sizes. Does the forecast show which is better?',
      a: `No. The fit picks ${fmtCount(s.fit.n)} and the rule ${fmtCount(s.rule.n)}, but the loss differs by ${f3(Math.abs(s.fitVsRule.dLoss))}, only ${pct(s.fitVsRule.pctOfBand, 0)} of the ${pc(s.bandPct)} band we put on the forecast. The difference is smaller than the noise (our arithmetic on the paper's fit).` },
    { q: `Why plan the run for the ${PCTL.hi}th-percentile GPU-hours instead of the median?`,
      a: `At the median, half of the draws cost more than the budget. In our toy the ${PCTL.hi}th percentile is ${times(s.spread)} the median. Planning for it cuts the FLOPs by ${pct(s.safe.cut, 0)} and raises the forecast loss by ${f3(s.safe.dLoss)}, ${pct(s.safe.pctOfBand, 0)} of the band: a small price for a run that fits.` },
    { q: 'What do the stop rules of lesson 7.10 add to the plan, and what can they not see?',
      a: `They end a bad run early: in lesson 7.10's toy the loud bug is stopped at ${w[1].stopLoss}% of the plan, and the silent bug, which leaves the loss on the forecast, only by the score rule at ${w[3].stopEval}%. A faint bug under the band is seen by neither. The authors of the playbook caught their real bug by scores: "${say('notLoss')}"` },
  ];
}
