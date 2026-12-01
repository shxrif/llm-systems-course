// Lesson 7.8, "Ablation design": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-ablation-design/ (README.txt says how each was saved).
// tests/check-t7-ablation-design.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');

// ---- the playbook's baseline ablation (Hugging Face SmolLM3 team), all read from the saved page ---------------------------
export const BASE = {
  name: 'Llama 3.2 1B shape', hidden: 2048, layers: 16, heads: 32, kvHeads: 8, inter: 8192, vocab: 128256,
  tokens: 45e9, gpus: 8, tokPerSecGpu: 42000, chinchillaTokens: 35e9,
  dp: 8, accum: 16, micro: 3, seq: 4096, steps: 20000,
  ablationTokens: 100e9, finalTokens: 11e12,
};
// parameter count of a Llama-style block: Q and O are hidden x hidden, K and V are hidden x (kv heads x head size), the gated
// feed-forward has three hidden x inter matrices, two layer norms per layer and one at the end; tied embeddings counted once
export function params({ kvHeads = BASE.kvHeads, tied = true } = {}) {
  const { hidden: d, layers: L, heads: H, inter, vocab } = BASE, head = d / H;
  const attn = 2 * d * d + 2 * d * kvHeads * head, mlp = 3 * d * inter, layer = attn + mlp + 2 * d;
  const embed = vocab * d;
  return { embed, layer, total: embed * (tied ? 1 : 2) + L * layer + d };
}

// ---- eval noise: the standard error of a score on n questions (Bernoulli, Miller 2024) -----------------------------------
export const EVAL = { n: 1000, p: 0.5, z: 1.96, level: 95, gapPoints: 1 };
export const seBern = (p, n) => Math.sqrt(p * (1 - p) / n);
// the published per-model 95% half-widths we can check our formula against (Madaan et al., Table 1; points of accuracy)
export const MADAAN = [{ name: 'HellaSwag', n: 10042, p: 0.7008, ci: 0.93, seedSd: 0.21 }, { name: 'COPA', n: 100, p: 0.788, ci: 8.30, seedSd: 2.15 }];

// ---- the toy: two arms, seed noise, how often is the call right? (made-up spread, our arithmetic) -----------------------------
export const TOY = { seedSd: 1.0, runs: 20000, seed: 7, seedsList: [1, 3], gaps: [0, 1], z: 1.96 };   // points of accuracy
export const GAPSEEDS = [1, 3, 10];   // seeds per arm shown in the gap table
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
function stream(seed) {
  let x = seed;
  const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  return () => { let t = 0; for (let i = 0; i < 12; i++) t += u(); return t - 6; };
}
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const g = stream(TOY.seed), out = [];
  for (const gap of TOY.gaps) for (const k of TOY.seedsList) {
    let looksWin = 0, bAhead = 0;
    for (let r = 0; r < TOY.runs; r++) {
      let sa = 0, sb = 0;
      for (let i = 0; i < k; i++) sa += 0 + TOY.seedSd * g();
      for (let i = 0; i < k; i++) sb += gap + TOY.seedSd * g();
      const d = sb / k - sa / k;
      if (d >= EVAL.gapPoints) looksWin++;
      if (d > 0) bAhead++;
    }
    out.push({ gap, k, looksWin, bAhead, looksWinP: looksWin / TOY.runs, bAheadP: bAhead / TOY.runs, half: TOY.z * Math.sqrt(2 / k) * TOY.seedSd });
  }
  return (toyMemo = out);
}

// ---- the toy: two loss curves that cross (made-up numbers; floor plus a power law in billions of tokens, lesson 7.2) --------------
export const CURVES = { floor: 1.8, a: { c: 2.8, alpha: 0.30 }, b: { c: 1.4, alpha: 0.15 }, tokens: [10e9, 45e9, 100e9, 1e12, 11e12] };
export const curveLoss = (arm, D) => CURVES.floor + CURVES[arm].c * Math.pow(D / 1e9, -CURVES[arm].alpha);
export const crossBillions = Math.pow(CURVES.a.c / CURVES.b.c, 1 / (CURVES.a.alpha - CURVES.b.alpha));   // c_a x^-a = c_b x^-b -> x = (c_a/c_b)^(1/(a-b)), x in billions
export function fmtTokens(n) { return n >= 1e12 ? `${+(n / 1e12).toPrecision(3)} trillion` : `${+(n / 1e9).toPrecision(3)} billion`; }

// ---- two changes at once (made-up effects, points of accuracy) ----------------------------------------------------------------
export const CHANGES = { one: 0.8, two: -0.6 };

// ---- the playbook's compute table (GPU-hours) --------------------------------------------------------------------------------
export const COST = [
  { key: 'main', label: 'main run', gpus: 384, days: 30, hours: 276480 },
  { key: 'pre', label: 'pretraining ablations', gpus: 192, days: 15, hours: 69120 },
  { key: 'mid', label: 'mid-training ablations', gpus: 192, days: 10, hours: 46080 },
  { key: 'reset', label: 'reset and debugging', gpus: 0, days: 0, hours: 46080 },   // 384 GPUs for 3 days and 192 for 4
  { key: 'total', label: 'total', gpus: 0, days: 0, hours: 437760 },
];
export const RESET = { a: [384, 3], b: [192, 4] };

let memo = null;
export function story() {
  if (memo) return memo;
  const g4 = params(), mha = params({ kvHeads: BASE.heads }), untied = params({ tied: false });
  const secs = BASE.tokens / (BASE.gpus * BASE.tokPerSecGpu), hours = secs / 3600;
  const gbs = BASE.dp * BASE.accum * BASE.micro * BASE.seq;
  const se = seBern(EVAL.p, EVAL.n), t = toy();
  const byKey = (k) => COST.find((c) => c.key === k);
  const abl = byKey('pre').hours + byKey('mid').hours + byKey('reset').hours;
  const cmp = MADAAN.map((m) => ({ ...m, ours: EVAL.z * seBern(m.p, m.n) * 100 }));
  const rows = CURVES.tokens.map((D) => { const la = curveLoss('a', D), lb = curveLoss('b', D); return { D, label: fmtTokens(D), la, lb, gap: la - lb, winner: la < lb ? 'A' : 'B' }; });
  return {
    g4, mha, untied, untiedMore: untied.total / g4.total - 1, tokensPerParam: BASE.tokens / g4.total, chinchillaPerParam: BASE.chinchillaTokens / g4.total,
    twentyPer: 20 * g4.total, hours, days: hours / 24, gpuHours: BASE.gpus * hours, gbs, stepsYaml: BASE.steps * gbs, stepsNeeded: Math.ceil(BASE.tokens / gbs),
    ratio: BASE.finalTokens / BASE.ablationTokens,
    se: se * 100, band: EVAL.z * se * 100, diffSe: Math.SQRT2 * se * 100, diffBand: EVAL.z * Math.SQRT2 * se * 100,
    nForOnePoint: Math.ceil((EVAL.z * Math.sqrt(EVAL.p * (1 - EVAL.p)) / (EVAL.gapPoints / 100)) ** 2),
    cmp, toy: t, seedsNeeded: Math.ceil(2 * (TOY.z * TOY.seedSd / EVAL.gapPoints) ** 2),
    rows, cross: crossBillions, flips: rows[1].winner !== rows[rows.length - 1].winner,
    net: CHANGES.one + CHANGES.two, abl, ablShareMain: abl / byKey('main').hours, ablShareTotal: abl / byKey('total').hours, sumOk: byKey('main').hours + byKey('pre').hours + byKey('mid').hours + byKey('reset').hours,
    resetHours: (RESET.a[0] * RESET.a[1] + RESET.b[0] * RESET.b[1]) * 24,
    oneRunSd: TOY.seedSd * Math.SQRT2,
    gapRows: GAPSEEDS.map((k) => {
      const seedOnly = EVAL.z * Math.sqrt(2 / k) * TOY.seedSd, both = EVAL.z * Math.sqrt(2 * TOY.seedSd ** 2 / k + 2 * (se * 100) ** 2);
      return { k, seedOnly, both, qShare: 1 - seedOnly ** 2 / both ** 2 };
    }),
    floor: EVAL.z * Math.SQRT2 * se * 100,
    seedShare: MADAAN.map((m) => ({ name: m.name, share: m.seedSd ** 2 / (m.seedSd ** 2 + (m.ci / EVAL.z) ** 2) })),
  };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pc = (x, d = 1) => `${x.toFixed(d)}%`;            // x already in percent
export const pts = (x, d = 1) => `${x.toFixed(d)} point${+x.toFixed(d) === 1 ? '' : 's'}`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const fmtB = (n, d = 2) => `${(n / 1e9).toFixed(d)}B`;
export const EXPR = {
  hours: 'tokens ÷ (GPUs × tokens per second per GPU)',
  gbs: 'data-parallel GPUs × accumulation steps × micro-batch × sequence length',
  se: 'sqrt(p × (1 − p) ÷ n)',
  diff: 'sqrt(2) × the standard error of one score',
  band: 'z × sqrt(2 ÷ seeds) × seed spread',
  both: 'z × sqrt(2 × seed spread² ÷ seeds + 2 × standard error²)',
  need: '(z × sqrt(p × (1 − p)) ÷ gap)²',
  cross: '(c of arm A ÷ c of arm B) ^ (1 ÷ (α of A − α of B))',
};
export const FORMULA = { curve: 'loss = floor + c ÷ (billions of tokens)^α', layer: 'attention + feed-forward + norms' };
export const CMD = { run: '~/.local/bin/python3.13 -I lessons/t7-ablation-design/t7-ablation-design.py' };

// ---- quotes: [text, file under sources/] ----
const T7 = 't7-ablation-design/', PB = T7 + 'smol-training-playbook.txt', MIL = T7 + 'papers/2411.00640.txt', MAD = T7 + 'papers/2406.10229.txt';
export const Q = {
  transfer: ['In our experience, if something hurts performance at small scale, you can confidently rule it out for large scale. But if something works at small scale, you’ll want to make sure you’ve trained on a reasonable number of tokens to conclude with high probability that these findings will extrapolate to larger scales.', PB],
  smolTokens: ['we trained the full 3B model on 100B tokens instead of the final 11T', PB],
  setup: ['Our main setup is a 1B transformer following the Llama 3.2 1B architecture trained on 45B tokens. This takes about a day and a half to train on a node of eight H100s using this Nanotron config (42k tokens per second per GPU).', PB],
  chin: ['though ~35B is Chinchilla-optimal for this model size', PB],
  cfgShape: ['hidden_size : 2048 num_hidden_layers : 16 num_attention_heads : 32 num_key_value_heads : 8 intermediate_size : 8192', PB],
  cfgVocab: ['vocab_size = 128256', PB],
  cfgBatch: ['batch_accumulation_per_replica : 16 micro_batch_size : 3', PB],
  cfgSteps: ['sequence_length : 4096 train_steps : 20000 # GBS * 20000 = 30B', PB],
  cfgDp: ['dp : 8', PB],
  gqaRow: ['Our baseline GQA (ratio 4) 32 8 16 1.24B', PB],
  mhaRow: ['MHA 32 32 16 1.34B Too large—not ablated', PB],
  tied: ['switching from tied to untied embeddings doubles our embedding parameters', PB],
  oneVar: ['Change only one variable per ablation, while keeping everything else constant.', PB],
  wiki: ['training on Wikipedia gives a lower loss than training on web pages (the next token is easier to predict), but that doesn’t mean you’d get a more capable model.', PB],
  tokenizer: ['if we change the tokenizer between runs, the losses aren’t directly comparable since text gets split differently.', PB],
  mono: ['Monotonicity: The benchmark scores should consistently improve as models train longer.', PB],
  lowNoise: ['Low noise: When we train models with the same setup but different random seeds, the benchmark scores shouldn’t vary wildly.', PB],
  rank: ['Ranking consistency: If one approach outperforms another at early stages, this ordering should remain stable as training continues.', PB],
  thousand: ['we only evaluate on 1,000 questions from each benchmark', PB],
  reseed: ['If you have enough compute, it might be worth rerunning the same ablations with different seeds to see how much the results vary.', PB],
  chase: ['(and if they’re noisy, we risk chasing noise!)', PB],
  costRows: ['Ablations (pretraining) 192 15 69,120 Ablations (mid-training) 192 10 46,080', PB],
  costMain: ['Main pretraining run 384 30 276,480', PB],
  costReset: ['Training reset / debugging 384 / 192 3 / 4 46,080', PB],
  costTotal: ['Total cost - - 437,760', PB],
  costText: ['Ablations and debugging consumed a total of 161,280 GPU hours, more than half the cost of our main training run (276,480 GPU hours).', PB],
  deepseek: ['In reality, it only reflects the final training run.', PB],
  seBern: ['\\mathrm{SE}_{\\rm Bernoulli}=\\sqrt{\\bar{s}(1-\\bar{s})/n}', MIL],
  paired: ['We can thus reduce the variance with paired differences as long as the conditional means of the model scores are correlated; that is to say, if the two models have some amount of agreement on which questions are “easy” and which questions are “hard”.', MIL],
  seeds: ['These 10 runs are identical, except for the model initialisation seed.', MAD],
  seedTokens: ['We train these models for 210 billion tokens', MAD],
  seedWant: ['we would want the performance increase to be larger than that due to random seed variance across different models trained in setup A.', MAD],
  seedBelow: ['Generally, the 7B seed variance is well below the 95% CI for the same benchmark', MAD],
  seedGround: ['To ground the seed variance numbers, we compare them with bootstrapped 95% confidence intervals on individual models', MAD],
  rowHella: ['Hellaswag 10042 25 70.08 0.21 0.93 0.99 0.99', MAD],
  rowCopa: ['COPA 100 50 78.80 2.15 8.30 0.56 0.90', MAD],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  smol: { label: 'Hugging Face, The Smol Training Playbook (a live page, no version shown)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  miller: { label: 'Miller, Adding Error Bars to Evals (arXiv 2411.00640, v1)', url: 'https://arxiv.org/abs/2411.00640' },
  madaan: { label: 'Madaan et al., Quantifying Variance in Evaluation Benchmarks (arXiv 2406.10229, v1)', url: 'https://arxiv.org/abs/2406.10229' },
};

export const WORK = {
  lead: 'Use this when you test one change on a small run and have to decide whether it is worth carrying into the big run.',
  rows: [
    { want: 'Set up a baseline you can trust.', do: 'Pick one small model and one token count, write the whole config down, and reuse it for every test.', check: 'Run the baseline twice with different seeds and look at how far the scores move before you test anything.' },
    { want: 'Change one thing at a time.', do: 'Alter one setting per run and keep the data, the token count, the seed handling, the evaluation and the library version identical.', check: 'Diff the two configs: exactly one line should differ, and the parameter counts should match or be accounted for.' },
    { want: 'Know the noise before you read a gap.', do: 'Compute the standard error of the score from the number of questions, and measure the seed spread with a few repeats.', check: 'Call a change real only if the gap is clearly larger than both, as the Python cell lets you try.' },
    { want: 'Say what the result is worth.', do: 'Rule out what hurts at small scale; for what helps, check that the ranking holds as tokens grow before you commit.', check: 'Rerun the two best settings on a longer run and see whether their order stays the same.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face, The Smol Training Playbook', url: SOURCES.smol.url, why: 'The ablation chapter this lesson follows, with the full setup, the evaluation principles and the compute table.' },
  { title: 'Miller, Adding Error Bars to Evals', url: SOURCES.miller.url, why: 'How to put a standard error on an evaluation score and why paired comparisons are tighter.' },
  { title: 'Madaan et al., Quantifying Variance in Evaluation Benchmarks', url: SOURCES.madaan.url, why: 'Ten training runs that differ only in the seed, and how much each benchmark moves between them.' },
];

export function quiz() {
  const s = story(), [a0, a1, b0, b1] = s.toy;
  return [
    { q: `A benchmark has ${fmtInt(EVAL.n)} questions and the model scores near ${pct(EVAL.p, 0)}. How big is the standard error, and what is the usual 95% band?`,
      a: `The standard error is ${EXPR.se}, which is ${pts(s.se, 2)} here, and the ${EVAL.level}% band is about ${pts(s.band, 1)} either way (our arithmetic, after Miller). That is only the question-sampling noise, not seed noise.` },
    { q: `Two arms differ by ${pts(EVAL.gapPoints, 0)} on that benchmark, one run each. Is that enough to call a winner?`,
      a: `No. The difference of two scores has a standard error of ${EXPR.diff}, or ${pts(s.diffSe, 2)}, so its ${EVAL.level}% band is about ${pts(s.diffBand, 1)}. Using the same questions for both arms (a paired comparison) tightens this, but it does not remove seed noise.` },
    { q: `In the toy, two arms are identical and the seed spread is ${pts(TOY.seedSd, 1)}. How often does one look better by at least ${pts(EVAL.gapPoints, 0)}?`,
      a: `With one seed each, ${pct(a0.looksWinP, 0)} of the time; with ${a1.k} seeds each, ${pct(a1.looksWinP, 0)} (our arithmetic, ${fmtInt(TOY.runs)} repeats). A change that does nothing often looks like a win when you run it once.` },
    { q: `The playbook says what hurts at small scale can be ruled out, but what helps needs care. Why is that not symmetric?`,
      a: `Our reading: a change that already hurts when the model is small and the run short gives you little reason to expect it to help later, but a gain can fade or flip as tokens grow. In our toy, arm B leads at ${s.rows[1].label} tokens and arm A leads at ${s.rows[4].label}; the curves cross near ${s.cross.toFixed(0)} billion (our arithmetic, made-up curves).` },
    { q: `You change the attention heads and the data mix in the same run, and the score rises by ${pts(CHANGES.one, 1)} from one and falls by ${pts(Math.abs(CHANGES.two), 1)} from the other. What do you see?`,
      a: `A net change of ${pts(s.net, 1)}, well inside the ${pts(s.oneRunSd, 2)} spread of a one-run comparison, so both effects are hidden. Testing one change per run, as the playbook says, shows each one (made-up effects).` },
  ];
}
