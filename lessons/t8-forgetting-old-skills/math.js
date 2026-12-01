// Lesson 8.6, "Forgetting old skills": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-forgetting-old-skills/ (README.txt says how each was saved).
// tests/check-t8-forgetting-old-skills.mjs finds every quote below, word for word, in its saved file.
// The demo is ours: a 4 by 4 weight matrix with two tasks. Its numbers are computed, not measured on any real model.

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f3 = (x) => x.toFixed(3);

// ---- the toy: one weight matrix W holds the old skill; a narrow new task wants part of it changed -----------------------------------
export const RNG = { mul: 48271, mod: 2147483647, seedWeights: 7, seedRun: 21 };    // Park-Miller, the same in the Python cell
export const TOY = {
  n: 4,            // W is n by n; the input has n numbers
  newCols: 2,      // the new task only ever sends input in the first two columns
  delta: 0.8,      // the new task wants these weights moved by this much: W[0][0] and W[1][1]
  steps: 200,      // one example per step
  lrFull: 0.1, lrLow: 0.005, lrLora: 0.1,
  replayLow: 0.25, replayHigh: 0.5,   // share of steps that use an old-task example
  vScale: 0.5,     // size of the random start of the LoRA matrix v
  floor: 0.15,     // our made-up floor: old-task error may not pass this
  every: 5,        // we look at a checkpoint every this many steps
};
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return (x / RNG.mod) * 2 - 1; }; };   // a number in (-1, 1)
const N = TOY.n, C = TOY.newCols;
const zeros = (n) => Array.from({ length: n }, () => 0);
const mv = (M, v) => M.map((row) => row.reduce((s, a, j) => s + a * v[j], 0));
export function weights() {
  const r = lcg(RNG.seedWeights);
  const A = Array.from({ length: N }, () => Array.from({ length: N }, () => r()));
  const B = A.map((row, i) => row.map((a, j) => (i === j && j < C ? a + TOY.delta : a)));
  return { A, B };
}
// Exact expected squared error. Old task: input uniform in (-1, 1) on all columns, so each column counts one third.
// New task: input only in the first two columns, the others are zero.
export function errors(W, A, B) {
  let old = 0, nw = 0;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const d = W[i][j] - A[i][j]; old += d * d; }
  for (let i = 0; i < N; i++) for (let j = 0; j < C; j++) { const d = W[i][j] - B[i][j]; nw += d * d; }
  return { old: old / 3, nw: nw / 3 };
}
// kind 'full' trains every weight; 'lora' trains W = A + u v^T (a rank-one change: u starts at zero, v starts small and random).
export function train(kind, lr, replay) {
  const { A, B } = weights(), r = lcg(RNG.seedRun);
  let W = A.map((row) => row.slice()), u = zeros(N);
  let v = Array.from({ length: N }, () => r() * TOY.vScale);
  const now = () => (kind === 'lora' ? A.map((row, i) => row.map((a, j) => a + u[i] * v[j])) : W);
  const e0 = errors(A, A, B).nw, trace = [];
  for (let s = 1; s <= TOY.steps; s++) {
    const coin = (r() + 1) / 2, raw = [r(), r(), r(), r()];
    const isOld = coin < replay;
    const x = raw.map((a, j) => (isOld || j < C ? a : 0));
    const e = mv(now(), x).map((p, i) => p - mv(isOld ? A : B, x)[i]);
    if (kind === 'lora') {
      const vx = v.reduce((a, b, j) => a + b * x[j], 0), ue = u.reduce((a, b, i) => a + b * e[i], 0);
      const gu = e.map((ei) => 2 * ei * vx), gv = x.map((xj) => 2 * ue * xj);
      u = u.map((a, i) => a - lr * gu[i]); v = v.map((a, j) => a - lr * gv[j]);
    } else W = W.map((row, i) => row.map((a, j) => a - lr * 2 * e[i] * x[j]));
    if (s % TOY.every === 0) { const er = errors(now(), A, B); trace.push({ step: s, gain: 1 - er.nw / e0, old: er.old }); }
  }
  const er = errors(now(), A, B);
  return { gain: 1 - er.nw / e0, old: er.old, trace };
}
export const RUNS = [
  { id: 'full', label: 'full, normal LR', kind: 'full', lr: TOY.lrFull, replay: 0 },
  { id: 'low', label: 'full, low LR', kind: 'full', lr: TOY.lrLow, replay: 0 },
  { id: 'rep25', label: 'full, replay 25%', kind: 'full', lr: TOY.lrFull, replay: TOY.replayLow },
  { id: 'rep50', label: 'full, replay 50%', kind: 'full', lr: TOY.lrFull, replay: TOY.replayHigh },
  { id: 'lora', label: 'rank-one change', kind: 'lora', lr: TOY.lrLora, replay: 0 },
];

// ---- the real measurement: Thinking Machines, post-trained Qwen3-8B, mid-training on internal documents -----------------------------
// Percentages as printed in the table of the saved post. IF-eval is an instruction-following test; "internal QA" is their own knowledge test.
export const TM = {
  base: { qa: 18, ife: 85 },
  all: { qa: 43, ife: 45 },        // trained on 100% internal documents
  mix: { qa: 36, ife: 79 },        // 70% documents, 30% chat data
  dist: { qa: 41, ife: 83 },       // that 70-30 model, then on-policy distillation
  docShare: 70, chatShare: 30,
};
// Our arithmetic: how many chat examples a mix needs per 1,000 document examples, and the size of a rank-16 adapter on Qwen3-8B.
export const REPLAY = { docs: 1000 };
export const CFG = { hidden: 4096, layers: 36, heads: 32, kvHeads: 8, headDim: 128, inter: 12288, totalBytes: 16381470720, bytesPerParam: 2, rank: 16 };

export function story() {
  const { A, B } = weights(), start = errors(A, A, B);
  const rows = RUNS.map((c) => { const t = train(c.kind, c.lr, c.replay); return { id: c.id, label: c.label, gain: t.gain, old: t.old, trace: t.trace }; });
  const by = Object.fromEntries(rows.map((x) => [x.id, x]));
  const full = by.full.trace, ok = full.filter((p) => p.old <= TOY.floor), pick = ok[ok.length - 1];
  const q = (k) => TM[k];
  const chatPerDocs = Math.ceil(REPLAY.docs * TM.chatShare / TM.docShare);
  const perLayer = [[CFG.hidden, CFG.heads * CFG.headDim], [CFG.hidden, CFG.kvHeads * CFG.headDim], [CFG.hidden, CFG.kvHeads * CFG.headDim],
    [CFG.heads * CFG.headDim, CFG.hidden], [CFG.hidden, CFG.inter], [CFG.hidden, CFG.inter], [CFG.inter, CFG.hidden]].reduce((s, [a, b]) => s + a + b, 0);
  const adapter = CFG.rank * CFG.layers * perLayer, total = CFG.totalBytes / CFG.bytesPerParam;
  return {
    startNew: start.nw, startOld: start.old, rows, by, pick, floor: TOY.floor,
    tm: { dropAll: q('base').ife - q('all').ife, dropMix: q('base').ife - q('mix').ife, dropDist: q('base').ife - q('dist').ife,
      qaAll: q('all').qa - q('base').qa, qaMix: q('mix').qa - q('base').qa, qaDist: q('dist').qa - q('base').qa,
      backDist: q('dist').ife - q('mix').ife, qaDistOverMix: q('dist').qa - q('mix').qa },
    chatPerDocs, perLayer, adapter, total, adapterShare: adapter / total, ratio: total / adapter,
    lrRatio: TOY.lrFull / TOY.lrLow, early: full.find((p) => p.step === 2 * TOY.every), oneDir: (TOY.delta * TOY.delta) / 3, leak: by.lora.old - (TOY.delta * TOY.delta) / 3,
    barsGain: rows.map((x) => ({ label: x.label, v: x.gain })), barsOld: rows.map((x) => ({ label: x.label, v: x.old })),
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const EXPR = {
  oldErr: 'sum of (W − W_start)² ÷ 3',
  chatNeed: 'documents × chat share ÷ documents share',
  adapter: 'rank × layers × (inputs + outputs of the seven matrices in a block)',
  ifeDrop: 'IF-eval before − IF-eval after',
};
export const FORMULA = { loss: 'squared error between the output and the target' };
export const CMD = { sdft: 'SDFTTrainer', lora: 'LoraConfig' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-forgetting-old-skills/';
const LORA = D + '2405.09673.txt', RAZOR = D + '2509.04259.txt', TMB = D + 'thinkingmachines-on-policy-distillation.txt', SDFT = D + 'trl-v1.19.0-docs-sdft_trainer.md';
export const Q = {
  loraLess: ["LoRA better maintains the base model's performance on tasks outside the target domain.", LORA],
  loraUnder: ['in the standard low-rank settings, LoRA substantially underperforms full finetuning.', LORA],
  trivial: ['It is trivial that models that change less when finetuned to a new target domain will forget less of the source domain.', LORA],
  tradeoff: ['Each dataset presents a unique tradeoff pattern which makes it difficult to conclude whether LoRA and full finetuning offer fundamentally different learning-forgetting tradeoffs.', LORA],
  worsen: ['forgetting tends to worsen with training duration.', LORA],
  highRank: ['Full finetuning finds high rank weight perturbations', LORA],
  loraLR: ["LoRA's best learning rates should be set one order of magnitude higher than that of full finetuning", LORA],
  razorKL: ['We find that the degree of forgetting is determined by the distributional shift, measured as the KL-divergence between the fine-tuned and base policy evaluated on the new task.', RAZOR],
  razorFar: ['whereas SFT can converge to distributions arbitrarily far from the base model.', RAZOR],
  razorOn: ['on-policy RL is implicitly biased towards KL-minimal solutions among the many that solve the new task', RAZOR],
  onOff: ['On-policy training samples rollouts from the student model itself, and assigns them some reward. Off-policy training relies on target outputs from some external source that the student learns to imitate.', TMB],
  noWeight: ['there is no weighting which maintains the original performance on IF-eval.', TMB],
  tmLora: ['LoRA learns less (knowledge) and still forgets its original post-training behaviors.', TMB],
  noPretrain: ["In this case, we don't have access to Qwen3's pretraining distribution.", TMB],
  sampleCost: ['at the cost of having to sample a large-scale dataset.', TMB],
  teacher: ['we run on-policy distillation with the earlier version of the model, Qwen3-8B, as the teacher on Tulu3 prompts.', TMB],
  mixSet: ['After fine-tuning on an 70-30 mix of internal document data and chat data, on-policy distillation recovers nearly full performance on IF-eval without losing any knowledge', TMB],
  table: ['Qwen3-8B 18% 85% + midtrain (100%) 43% 45% + midtrain (70%) 36% 79% + midtrain (70%) + distill 41% 83%', TMB],
  oneFwd: ["Querying the teacher's log probabilities also requires just a single forward pass from the larger model, while the trajectories are generated by the smaller and cheaper student.", TMB],
  decay: ['the degradation eventually flattens and slowly begins to recover as the learning rate decays. However, performance never fully recovers.', TMB],
  sdftOff: ['Plain supervised fine-tuning trains on the demonstration text off-policy, which tends to overwrite prior capabilities.', SDFT],
  cfgHidden: ['"hidden_size": 4096,', D + 'Qwen_Qwen3-8B-config.json'],
  cfgLayers: ['"num_hidden_layers": 36,', D + 'Qwen_Qwen3-8B-config.json'],
  cfgHeads: ['"num_attention_heads": 32,', D + 'Qwen_Qwen3-8B-config.json'],
  cfgKv: ['"num_key_value_heads": 8,', D + 'Qwen_Qwen3-8B-config.json'],
  cfgHd: ['"head_dim": 128,', D + 'Qwen_Qwen3-8B-config.json'],
  cfgInter: ['"intermediate_size": 12288,', D + 'Qwen_Qwen3-8B-config.json'],
  cfgBytes: ['"total_size": 16381470720', D + 'Qwen_Qwen3-8B-safetensors-index.json'],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  lora: { label: 'Biderman et al., "LoRA Learns Less and Forgets Less" (arXiv, Llama-2-7B on code and math)', url: 'https://arxiv.org/abs/2405.09673' },
  razor: { label: 'Shenfeld, Pari and Agrawal, "RL\'s Razor: Why Online Reinforcement Learning Forgets Less" (arXiv)', url: 'https://arxiv.org/abs/2509.04259' },
  tm: { label: 'Thinking Machines Lab, "On-Policy Distillation" (blog post, Qwen3-8B mid-training example)', url: 'https://thinkingmachines.ai/blog/on-policy-distillation/' },
  sdft: { label: `Hugging Face TRL ${TRL_VERSION} docs: SDFT trainer (self-distillation)`, url: GH('huggingface', 'trl', TRL_VERSION, 'docs/source/sdft_trainer.md') },
  qwen: { label: 'Qwen3-8B config.json and weight index (shapes and file size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you fine-tune a chat model on a narrow job and want to keep what it could already do.',
  rows: [
    { want: 'Know what you can lose.', do: 'Score the base model on the old skills you care about before any training, and keep those scores.', check: 'After training, the same tests run with the same settings give the drop for each skill.' },
    { want: 'Move less.', do: 'Use a learning rate and a number of steps that the new skill needs and no more, and save checkpoints.', check: 'Pick the last checkpoint where every old score is above your floor, not the final one.' },
    { want: 'Keep old behaviour in the batch.', do: 'Mix in examples of the old behaviour. If you do not have the original data, sample the model itself on broad prompts and use its own answers.', check: 'The old scores stay above the floor, and the new score is what you need.' },
    { want: 'Limit how much can change.', do: 'Train a small adapter (LoRA) on a frozen model, with a learning rate swept for it, not copied from full tuning.', check: 'Compare the new-skill score with a full run: a small adapter may learn less.' },
    { want: 'Restore a skill that dropped.', do: 'Run on-policy distillation with the earlier model as teacher on broad prompts.', check: 'The old scores come back and the new score does not fall.' },
  ],
};

export const DEEPER = [
  { title: 'LoRA Learns Less and Forgets Less', url: SOURCES.lora.url, why: 'Full tuning against LoRA on code and math, with learning and forgetting plotted together.' },
  { title: 'RL\'s Razor', url: SOURCES.razor.url, why: 'Why forgetting follows how far the model moves on the new task, and why on-policy training moves it less.' },
  { title: 'On-Policy Distillation', url: SOURCES.tm.url, why: 'The Qwen3-8B example with documents, chat data, LoRA and distillation, and how the method works.' },
  { title: 'TRL: SDFT trainer', url: SOURCES.sdft.url, why: 'A library trainer that learns from demonstrations while sampling from the model itself.' },
];

export function quiz() {
  const s = story(), t = s.tm;
  return [
    { q: 'Why can fine-tuning on a narrow job damage skills that are not in the new data?',
      a: `The same weights hold every skill. Moving them for the new job also moves them for the old ones. In our toy the old-task error is ${EXPR.oldErr}, so every weight that moves adds to it. The Qwen3-8B example in the Thinking Machines post: IF-eval fell from ${TM.base.ife} to ${TM.all.ife} after training on documents only.` },
    { q: 'In the toy, the low learning rate got most of the new skill with a small old-task error. Why is that not a free lunch?',
      a: `It stopped early. In our run it gained ${pct(s.by.low.gain)} of the new skill against ${pct(s.by.full.gain)} for the normal rate, with an old-task error of ${f3(s.by.low.old)} against ${f3(s.by.full.old)}. The normal-rate run was at ${pct(s.early.gain)} with error ${f3(s.early.old)} after only ${s.early.step} steps, so the low rate mostly walks the same path more slowly. It still needs a floor and a checkpoint rule.` },
    { q: `A team mixes ${TM.chatShare}% chat data into mid-training and the instruction score still falls. Is that a bug?`,
      a: `No. In the post, the mix with ${TM.chatShare}% chat data kept IF-eval at ${TM.mix.ife}, ${t.dropMix} points below the base model's ${TM.base.ife}. The post says: "${say('noWeight')}" Replay lowers forgetting; it did not remove it there.` },
    { q: 'LoRA trains far fewer weights. Does that make it the fix for forgetting?',
      a: `Only partly. ${say('loraLess')} But ${say('loraUnder')} On Qwen3-8B the post reports: "${say('tmLora')}" Our arithmetic: a rank-${CFG.rank} adapter on all seven matrices is about ${pct(s.adapterShare, 2)} of the weights, and in our toy a rank-one change reached ${pct(s.by.lora.gain)} of the new skill.` },
    { q: 'What does on-policy distillation need that plain SFT does not?',
      a: `Two things: the student must write its own answers on broad prompts, and a teacher (here the earlier Qwen3-8B) must score each token of them. Plain SFT only reads fixed text. In the post, this step took IF-eval from ${TM.mix.ife} to ${TM.dist.ife} and left the knowledge score at ${TM.dist.qa}, up from ${TM.base.qa} before any training.` },
  ];
}
