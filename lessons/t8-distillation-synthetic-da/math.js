// Lesson 8.5, "Distillation and synthetic data": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-distillation-synthetic-da/ (README.txt says how each was saved).
// tests/check-t8-distillation-synthetic-da.mjs finds every quote below, word for word, in its saved file.
// The demos (a six-token teacher, a two-peak teacher, sample counts, a slip rate) are ours and made up; nothing here was trained.

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const RNG = { mul: 48271, mod: 2147483647, seed: 11 };    // Park-Miller, the same in the Python cell

// ---- the pair: Qwen3-8B teacher, Qwen3-0.6B student (vocabulary from their config files; weight bytes from the 8B safetensors index) ----
export const VOCAB = 151936, BF16_BYTES = 2, TEACHER_WEIGHT_BYTES = 16381470720;
export const ANSWER_TOKENS = 128;     // TRL's default max_new_tokens for GKD (gkd_config.py)
export const ANSWERS = 10000;         // our assumption: a small distillation set
export const TOPK = 64, TOPK_BYTES = 4 + 2;   // our assumption: keep 64 (token id as int32, value as BF16) per position
export const INT32_BYTES = 4;

// ---- toy 1: a six-token teacher (logits are made up) -------------------------------------------------------------------------------------
export const TOY = { tokens: ['Paris', 'Lyon', 'a', 'the', 'blue', 'seven'], logits: [9, 5.5, 4.5, 3, 0.5, -1], temps: [1, 2, 4], prompt: 'The capital of France is' };
export function softmax(z, T) {
  const m = Math.max(...z), e = z.map((v) => Math.exp((v - m) / T)), s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// ---- toy 2: how much of the teacher's distribution does a sample copy? -------------------------------------------------------------
export const SAMPLE = { ns: [1, 10, 100, 1000], repeats: 200 };
export function sampleStudy() {
  const p = softmax(TOY.logits, 1);
  let x = RNG.seed;
  return SAMPLE.ns.map((n) => {
    let tvSum = 0, seenSum = 0;
    for (let r = 0; r < SAMPLE.repeats; r++) {
      const counts = p.map(() => 0);
      for (let i = 0; i < n; i++) {
        x = (x * RNG.mul) % RNG.mod;
        const u = x / RNG.mod;
        let cum = 0, idx = p.length - 1;
        for (let k = 0; k < p.length; k++) { cum += p[k]; if (u < cum) { idx = k; break; } }
        counts[idx]++;
      }
      let tv = 0;
      counts.forEach((c, k) => { tv += Math.abs(c / n - p[k]); });
      tvSum += tv / 2;
      seenSum += counts.filter((c) => c > 0).length;
    }
    return { n, tv: tvSum / SAMPLE.repeats, seen: seenSum / SAMPLE.repeats };
  });
}

// ---- toy 3: a student with one peak against a teacher with two (forward and reverse KL) ----------------------------------
export const KL = { size: 10, peaks: [1, 8], weights: [0.6, 0.4], sigma: 0.7, gap: [3, 6], centres: 19, widths: [0.5, 0.7, 1, 1.5, 2, 3, 4] };
const bell = (c, s) => { const v = Array.from({ length: KL.size }, (_, i) => Math.exp(-((i - c) ** 2) / (2 * s * s))), t = v.reduce((a, b) => a + b, 0); return v.map((y) => y / t); };
export function klStudy() {
  const A = bell(KL.peaks[0], KL.sigma), B = bell(KL.peaks[1], KL.sigma);
  const P = A.map((a, i) => KL.weights[0] * a + KL.weights[1] * B[i]);
  const fwd = (Q) => P.reduce((s, p, i) => s + p * Math.log(p / Q[i]), 0), rev = (Q) => Q.reduce((s, q, i) => s + q * Math.log(q / P[i]), 0);
  let bf = null, br = null;
  for (let j = 0; j < KL.centres; j++) for (const w of KL.widths) {
    const c = j * 0.5, Q = bell(c, w), f = fwd(Q), r = rev(Q);
    if (!bf || f < bf.kl) bf = { c, w, kl: f, Q };
    if (!br || r < br.kl) br = { c, w, kl: r, Q };
  }
  const gap = (Q) => Q.slice(KL.gap[0], KL.gap[1] + 1).reduce((a, b) => a + b, 0);
  const peak = (Q, k) => Q[KL.peaks[k]];
  return { P, forward: { c: bf.c, w: bf.w, kl: bf.kl, gap: gap(bf.Q), q: bf.Q, a: peak(bf.Q, 0), b: peak(bf.Q, 1) }, reverse: { c: br.c, w: br.w, kl: br.kl, gap: gap(br.Q), q: br.Q, a: peak(br.Q, 0), b: peak(br.Q, 1) }, teacherGap: gap(P), teacherA: P[KL.peaks[0]], teacherB: P[KL.peaks[1]] };
}

// ---- toy 4: slips (made up) ----------------------------------------------------------------------------------------------------
export const SLIP = { eps: 0.02, lengths: [20, ANSWER_TOKENS] };

// ---- numbers quoted from the papers, checked by the test against the saved text -------------------------------------------------
export const GKD = { gains: { summarization: 2.1, translation: 1.7, arithmetic: 1.9 } };        // relative gains over baseline KD, averaged over T5 students (arXiv 2306.13649, introduction)
export const NMT = { faster: 10 };                      // arXiv 1606.07947 abstract: 10 times faster
export const SI = { instructions: 52, gain: 33, rouge: 0.7 };   // arXiv 2212.10560: 52K instructions, 33% absolute on SuperNI, ROUGE-L below 0.7
export const R1D = { samples: 800, epochs: [2, 3], ctx: 32768 };   // arXiv 2501.12948 (v2), appendix B.3.3 and B.4.3: 800k samples, 2 to 3 epochs, maximum context 32,768 tokens
export const TRL_DEFAULTS = { temperature: 0.9, lmbda: 0.5, beta: 0.5, maxNew: ANSWER_TOKENS };   // gkd_config.py

export function story() {
  const per = VOCAB * BF16_BYTES, ans = ANSWER_TOKENS * per, all = ANSWERS * ans, topPer = TOPK * TOPK_BYTES;
  const t = TOY.temps.map((T) => { const p = softmax(TOY.logits, T); return { T, p, paris: p[0], lyon: p[1], blue: p[4], off: 1 - p[0], lyonOverBlue: p[1] / p[4] }; });
  const study = sampleStudy(), kl = klStudy();
  const slip = SLIP.lengths.map((L) => ({ L, any: 1 - Math.pow(1 - SLIP.eps, L) }));
  return {
    V: VOCAB, per, ans, all, allGB: all / 1e9, ansMB: ans / 1e6, topPer, topAns: ANSWER_TOKENS * topPer, topRatio: per / topPer, hardAns: ANSWER_TOKENS * INT32_BYTES,
    long: { L: R1D.ctx, ans: R1D.ctx * per, ansGB: R1D.ctx * per / 1e9, ratio: R1D.ctx / ANSWER_TOKENS }, r1: R1D,
    teacherGB: TEACHER_WEIGHT_BYTES / 1e9, t, study, kl, slip, eps: SLIP.eps,
    // our mean-of-two reading of how much each T keeps off the top token
    gains: GKD.gains, faster: NMT.faster, si: SI, defaults: TRL_DEFAULTS, ns: SAMPLE.ns, repeats: SAMPLE.repeats,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const CMD = {
  gkd: 'GKDTrainer',
  gkdCfg: 'GKDConfig',
  lmbda: 'lmbda', beta: 'beta', seqKd: 'seq_kd', temp: 'temperature', maxNew: 'max_new_tokens',
  supervised: 'lmbda=0.0',
  onPolicy: 'lmbda=1.0',
  forwardKl: 'beta=0.0', reverseKl: 'beta=1.0',
  distTrainer: 'DistillationTrainer',
};
export const EXPR = {
  perPos: `${fmtInt(VOCAB)} tokens × ${BF16_BYTES} bytes`,
  perAnswer: `${ANSWER_TOKENS} positions × ${fmtInt(VOCAB * BF16_BYTES)} bytes`,
  topK: `${TOPK} values × (${INT32_BYTES} + ${BF16_BYTES} bytes)`,
  slip: `1 − (1 − ${SLIP.eps})^L`,
};
export const FORMULA = {
  soft: 'softmax of (logit ÷ T)',
  slip: 'chance of at least one slip = 1 − (1 − per-token slip chance) to the power of the length',
  fwd: 'forward KL: the teacher’s chances times the log of teacher over student',
  rev: 'reverse KL: the student’s chances times the log of student over teacher',
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-distillation-synthetic-da/', P = D + 'papers/', TRLF = D + 'trl-v1.19.0-';
const HIN = P + '1503.02531.txt', KIM = P + '1606.07947.txt', GKDP = P + '2306.13649.txt', SIP = P + '2212.10560.txt', COL = P + '2305.17493.txt';
const R1P = P + '2501.12948.txt', TRDT = TRLF + 'docs-distillation_trainer.md';
const TRT = TRLF + 'trl-experimental-gkd-gkd_trainer.py', TRC = TRLF + 'trl-experimental-gkd-gkd_config.py', TRD = TRLF + 'docs-gkd_trainer.md';
export const Q = {
  softer: ['Using a higher value for T produces a softer probability distribution over classes.', HIN],
  ratios: ['much of the information about the learned function resides in the ratios of very small probabilities in the soft targets.', HIN],
  bmw: ['BMW, for example, may only have a very small chance of being mistaken for a garbage truck, but that mistake is still many times more probable than mistaking it for a carrot.', HIN],
  special: ['matching the logits of the cumbersome model is actually a special case of distillation.', HIN],
  gradScale: ['the magnitudes of the gradients produced by the soft targets scale as 1/T^{2} it is important to multiply them by T^{2}', HIN],
  seqKd: ['Student is trained on the teacher-generated data, which is the result of running beam search and taking the highest-scoring sequence with the teacher model.', KIM],
  propagate: ['wrong predictions can propagate forward at test-time.', KIM],
  faster: ['Our best student model runs 10 times faster than its state-of-the-art teacher with little loss in performance.', KIM],
  mismatch: ['distilling auto-regressive student models using such approaches results in train-inference distribution mismatch.', GKDP],
  partial: ['the partial sequences encountered by the student during the auto-regressive generation phase at inference can be quite different from the ones seen during the training phase.', GKDP],
  cascade: ['this mismatch can have a cascading effect', GKDP],
  onPolicy: ['GKD trains the student on its self-generated sequences that are on-policy, instead of a fixed set of outputs sequences, using teacher probabilities as expert labels on these sequences.', GKDP],
  gains: ['we see relative gains of \\mathbf{2.1}× on summarization, \\mathbf{1.7}× on machine translation, and \\mathbf{1.9}× on arithmetic reasoning tasks, compared to the performance improvements achieved with baseline KD methods', GKDP],
  teacherT5: ['We use supervised fine-tuned T5-XL ( \\sim 3 B params) as the teacher.', GKDP],
  covering: ['forward KL is mode-covering', GKDP],
  seeking: ['Reverse KL is mode-seeking', GKDP],
  seekingTrade: ['mode-seeking divergences, such as reverse KL, prioritize the tokens where the teacher assigns high probability, which can avoid low-quality generations but at the expense of less diverse generations for a given input.', GKDP],
  taskDep: ['Our experiments indicate that optimal divergence seems to be task-dependent.', GKDP],
  pipeline: ['Our pipeline generates instructions, input, and output samples from a language model, then filters invalid or similar ones before using them to finetune the original model.', SIP],
  rouge: ['a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7.', SIP],
  siGain: ['finetuning GPT3 on this data leads to a 33% absolute improvement on SuperNI over the original GPT3', SIP],
  si52: ['we release a large synthetic dataset of 52K instructions', SIP],
  siTail: ['LMs\' largest gains correspond to the frequent uses of languages (head of the language use distribution), and there might be minimal gains in the low-frequency contexts.', SIP],
  collapse: ['use of model-generated content in training causes irreversible defects in the resulting models, where tails of the original content distribution disappear.', COL],
  collapseDef: ['generated data end up polluting the training set of the next generation of models', COL],
  trlLmbda: ['Lambda parameter that controls the student data fraction (i.e., the proportion of on-policy student-generated outputs).', TRC],
  trlBeta: ['When beta is `0.0`, the loss is the KL divergence. When beta is `1.0`, the loss is the Inverse KL Divergence.', TRC],
  trlSeqKd: ['Seq_kd parameter that controls whether to perform Sequence-Level KD (can be viewed as supervised FT on teacher-generated output).', TRC],
  trlAuthors: ['The authors find that on-policy data (high `lmbda`) performs better and the optimal `beta` varied depending on the task and evaluation method.', TRD],
  trlVocab: ['which requires a shared vocabulary.', TRT],
  trlGold: ['GOLD for cross-tokenizer distillation.', TRT],
  trlTeacherEval: ['self.teacher_model.eval()', TRT],
  trlNoGrad: ['with torch.no_grad():', TRT],
  trlShape: ['Tensor of shape (batch_size, sequence_length, vocab_size)', TRT],
  trlMask: ['mask = labels != -100', TRT],
  trlRandom: ['if random.random() <= self.lmbda:', TRT],
  trlTemp: ['student_logits = student_logits / temperature', TRT],
  trlSample: ['"temperature": args.temperature,', TRT],
  trlLossCall: ['labels=shifted_labels, beta=self.beta, num_items_in_batch=num_items_in_batch,', TRT],
  trlFull: ['never materializes the full logits.', TRT],
  r1NoRl: ['For distilled models, we apply only SFT and do not include an RL stage, even though incorporating RL could substantially boost model performance.', R1P],
  r1Vs: ['distilling more powerful models into smaller ones yields excellent results, whereas smaller models relying on the large-scale RL mentioned in this paper require enormous computational power and may not even achieve the performance of distillation.', R1P],
  r1Beyond: ['advancing beyond the boundaries of human intelligence may still require more powerful base models and larger-scale reinforcement learning.', R1P],
  r1Epochs: ['we fine-tune the corresponding base model for 2–3 epochs using the 800k data', R1P],
  r1Ctx: ['The maximum context length is 32,768 tokens', R1P],
  r1Rejection: ['generate reasoning trajectories by performing rejection sampling from the checkpoint of the first-stage RL training.', R1P],
  trlDistOn: ["trains a smaller student model to match a teacher's next-token distribution on the student's own on-policy generations.", TRDT],
  trlDistWhy: ['Learning from its own generations lets the student correct its own mistakes, which generally outperforms off-policy distillation.', TRDT],
  trlVllm: ['`DistillationTrainer` covers this run and additionally supports vLLM generation and a chunked loss that', TRT],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  hinton: { label: 'Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network (arXiv 1503.02531)', url: 'https://arxiv.org/abs/1503.02531' },
  kim: { label: 'Kim and Rush, Sequence-Level Knowledge Distillation (arXiv 1606.07947)', url: 'https://arxiv.org/abs/1606.07947' },
  gkd: { label: 'Agarwal et al., On-policy Distillation of Language Models: Learning from Self-Generated Mistakes (arXiv 2306.13649)', url: 'https://arxiv.org/abs/2306.13649' },
  selfInstruct: { label: 'Wang et al., Self-Instruct: Aligning Language Models with Self-Generated Instructions (arXiv 2212.10560)', url: 'https://arxiv.org/abs/2212.10560' },
  collapse: { label: 'Shumailov et al., The Curse of Recursion: Training on Generated Data Makes Models Forget (arXiv 2305.17493)', url: 'https://arxiv.org/abs/2305.17493' },
  trlDoc: { label: `TRL ${TRL_VERSION} docs: Generalized Knowledge Distillation trainer`, url: GH('huggingface', 'trl', TRL_VERSION, 'docs/source/gkd_trainer.md') },
  trlTrainer: { label: `TRL ${TRL_VERSION}: the GKD trainer code (gkd_trainer.py)`, url: GH('huggingface', 'trl', TRL_VERSION, 'trl/experimental/gkd/gkd_trainer.py') },
  trlConfig: { label: `TRL ${TRL_VERSION}: the GKD settings and their defaults (gkd_config.py)`, url: GH('huggingface', 'trl', TRL_VERSION, 'trl/experimental/gkd/gkd_config.py') },
  r1: { label: 'DeepSeek-AI, DeepSeek-R1 (arXiv 2501.12948, version v2: distillation in section 4.1 and appendix B.3.3 and B.4.3)', url: 'https://arxiv.org/abs/2501.12948' },
  trlDist: { label: `TRL ${TRL_VERSION} docs: Distillation trainer (on-policy)`, url: GH('huggingface', 'trl', TRL_VERSION, 'docs/source/distillation_trainer.md') },
  qwen8: { label: 'Qwen3-8B config.json (vocabulary size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwen06: { label: 'Qwen3-0.6B config.json (vocabulary size)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
  qwen8Index: { label: 'Qwen3-8B model.safetensors.index.json (total weight bytes)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const WORK = {
  lead: 'Use this when you want a small model to copy a bigger one for your own job, or to train on answers a bigger model wrote.',
  rows: [
    { want: 'Pick a teacher and a student that can talk to each other.', do: 'Choose two models with the same vocabulary, such as Qwen3-8B and Qwen3-0.6B, so the student can be compared with the teacher token by token. Check the licence or terms of the teacher before you train on its outputs.', check: 'Compare `vocab_size` in the two config files. GKDTrainer stops with an error if they differ, and its message points to GOLD for different tokenizers.' },
    { want: 'Start with the cheapest recipe.', do: 'Have the teacher answer your prompts, drop duplicates and bad answers, then fine-tune the student on the kept answers with the usual SFT loss and loss mask. For a reasoning teacher, keep the whole long trace, check the final answer against a known one, and read some traces end to end (the reasoning-recipe lesson).', check: 'Read a handful of the kept answers yourself before training, and score the student on prompts it never saw.' },
    { want: 'Match the teacher more closely than answers allow.', do: 'Use GKDTrainer with `lmbda` at zero so the student learns the teacher\'s whole distribution on fixed text. Both models sit in memory and the loss reads a full row of scores per position.', check: 'Watch peak memory and the loss on held-out prompts, then compare a task score with the answers-only run.' },
    { want: 'Fix the student\'s own mistakes.', do: 'Raise `lmbda` so the student writes some of its own answers and the teacher scores them. Try `beta` at both ends before settling on a value.', check: 'Run the same prompts and the same eval at `lmbda` zero and at your value; generation adds time to every step.' },
    { want: 'Use synthetic data without narrowing the model.', do: 'Filter near-duplicates, keep human-written examples in the mix, and keep a held-out set of prompts the teacher never wrote.', check: 'Test on rare cases, not only on average prompts: the research on training with generated data finds the rare cases disappear first.' },
  ],
};

export const DEEPER = [
  { title: 'Hinton, Vinyals and Dean: Distilling the Knowledge in a Neural Network', url: SOURCES.hinton.url, why: 'The original soft-target idea, with temperature and the reason the small probabilities carry knowledge.' },
  { title: 'DeepSeek-AI: DeepSeek-R1', url: SOURCES.r1.url, why: 'Long reasoning answers from a big model used as plain fine-tuning data for small ones, and what the authors say that route cannot do.' },
  { title: 'Agarwal et al.: On-policy Distillation of Language Models', url: SOURCES.gkd.url, why: 'The paper behind the GKD trainer: student-written sequences, teacher scores and the choice of divergence.' },
  { title: 'TRL: Generalized Knowledge Distillation trainer', url: SOURCES.trlDoc.url, why: 'The three settings, the dataset format and a runnable example.' },
];

export function quiz() {
  const s = story(), t1 = s.t[0], t3 = s.t[2], k = s.kl;
  return [
    { q: 'The teacher is sure the next word is Paris. Why train the student on the whole row of scores and not just on Paris?',
      a: `The other scores say which wrong words are less wrong. In our made-up row, at T = ${t1.T}, Lyon is ${fmtInt(t1.lyonOverBlue)} times as likely as blue, though both are tiny (${pct(t1.lyon, 2)} and ${pct(t1.blue, 2)}). A hard label shows none of that. Hinton and colleagues: "${say('ratios')}"` },
    { q: 'Why do teams not save the teacher\'s full scores for a whole dataset?',
      a: `One position is ${EXPR.perPos} = ${fmtInt(s.per)} bytes; ${EXPR.perAnswer} = ${fmtMB(s.ans)} for one default-length answer, and ${fmtInt(ANSWERS)} answers would be ${fmtGB(s.all)} (our arithmetic). Keeping only the top ${TOPK} per position needs ${fmtInt(s.topPer)} bytes, ${times(s.topRatio, 1)} less. GKDTrainer instead runs the teacher on each batch.` },
    { q: 'What does the seq_kd setting change?',
      a: `The text, on the batches where the student does not write its own (lmbda decides that by a coin flip). With seq_kd, the teacher writes the answers and the student learns from them, as in sequence-level distillation. Without it, those batches use your dataset's answers. The loss itself still compares the two models' scores token by token.` },
    { q: 'A small student faces a teacher that has two good answers. Which divergence copies one of them cleanly?',
      a: `Reverse KL. In our two-peak toy it picked a narrow student on one peak that put ${pct(k.reverse.gap, 1)} of its chance in the gap between them, where forward KL's wide student put ${pct(k.forward.gap, 1)}. The price: reverse KL ignores the second peak (${f3(k.reverse.b)} against the teacher's ${f3(k.teacherB)}). GKD's paper says the best choice depends on the task.` },
    { q: 'Why does on-policy training help?',
      a: `Because the student will meet its own mistakes when it writes. With a made-up slip chance of ${pct(s.eps, 0)} per token, a ${s.slip[1].L}-token answer has at least one slip ${pct(s.slip[1].any, 1)} of the time (our arithmetic). After a slip the text is not any teacher sentence. On-policy data trains on exactly those places, with the teacher scoring each next token.` },
  ];
}
