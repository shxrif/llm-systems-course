// Lesson 9.17, "The IOI circuit": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-ioi-circuit/ (its README.txt says how each was made).
// tests/check-t9-ioi-circuit.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the paper's own numbers (Wang et al. 2022, GPT-2 small); the test finds each one in the saved text ------------------------
export const GPT2 = { layers: 12, heads: 12 };            // config.json: n_layer, n_head
export const QW = { layers: 36, heads: 32 };              // Qwen3-8B config.json: num_hidden_layers, num_attention_heads
export const PAPER = {
  examples: 100000, ldiff: 3.56, ioWins: 99.3, ioProb: 49,
  nHeads: 26, classes: 7, pairsPct: 1.1, templates: 15,
  mover: ['9.6', '9.9', '10.0'], negative: ['10.7', '11.10'], inhibit: ['7.3', '7.9', '8.6', '8.10'],
  moverAttn: 0.59, inhAttn: 0.51, copyAbove: 95, copyAvg: 20,
  backupDrop: 5, backups: 8,
  faithGap: 0.46, faithPct: 13, faithKeep: 87, incompl: 3.09, incomplPct: 87, minimalPct: 1,
};

// ---- the toy: 14 attention heads in five jobs and one sentence shape; only seeded noise varies from sentence to sentence ------
// Sentence "A B ... B gives to": three name positions [IO, S1, S2]. dup heads see that S2 repeats S1. inh heads turn that into a query
// signal Q. mov heads attend with softmax scores [0, -Q, -Q] and copy: they write w * (attention on IO - attention on S) into the
// IO-minus-S logit difference. neg heads do the same with a minus sign. bak heads write little, unless movers are knocked out
// (a compensation rule WE wrote, to mimic the paper's finding; its strength is our choice). oth heads write almost nothing.
export const TOY = { runs: 400, seed: 5, noise: 0.1, gainInh: 2, wMov: 1.2, wNeg: 0.5, wBakIdle: 0.1, wBakComp: 1.7, wOth: 0.01 };
export const HEADS = [
  { id: 'dupA', kind: 'dup' }, { id: 'dupB', kind: 'dup' }, { id: 'inhA', kind: 'inh' }, { id: 'inhB', kind: 'inh' },
  { id: 'movA', kind: 'mov' }, { id: 'movB', kind: 'mov' }, { id: 'movC', kind: 'mov' }, { id: 'negA', kind: 'neg' },
  { id: 'bakA', kind: 'bak' }, { id: 'bakB', kind: 'bak' },
  { id: 'othA', kind: 'oth' }, { id: 'othB', kind: 'oth' }, { id: 'othC', kind: 'oth' }, { id: 'othD', kind: 'oth' },
];
const ids = (kinds) => HEADS.filter((h) => kinds.includes(h.kind)).map((h) => h.id);
export const CIRCUIT = ids(['dup', 'inh', 'mov', 'neg', 'bak']);   // our full circuit
export const NAIVE = ids(['dup', 'inh', 'mov']);                    // the circuit you would write after the first sweeps

let sentMemo = null;
function sentences() {
  if (sentMemo) return sentMemo;
  let x = TOY.seed;
  sentMemo = [];
  for (let n = 0; n < TOY.runs; n++) {
    const eps = [];
    for (let i = 0; i < HEADS.length; i++) { x = (x * RNG.mul) % RNG.mod; eps.push((((x % 2001) - 1000) / 1000) * TOY.noise); }
    sentMemo.push(eps);
  }
  return sentMemo;
}
// knock: heads whose output is set to the reference value (nothing written to IO minus S). patch: heads whose output on the path we
// study is replaced by its value on the ABC sentence (also nothing). A patched head is not "missing" for the backup rule: path
// patching changes one path in one run and the other heads are not told.
function forward(eps, knock, patch) {
  const off = (h) => knock.has(h.id) || patch.has(h.id);
  let fsum = 0, nd = 0;
  HEADS.forEach((h, i) => { if (h.kind === 'dup') { nd++; fsum += off(h) ? 0 : 1 + eps[i]; } });
  const flag = fsum / nd;
  let Q = 0;
  HEADS.forEach((h, i) => { if (h.kind === 'inh') Q += off(h) ? 0 : TOY.gainInh * flag * (1 + eps[i]); });
  const aIO = 1 / (1 + 2 * Math.exp(-Q)), diff = 2 * aIO - 1;
  let nMov = 0, gone = 0;
  HEADS.forEach((h) => { if (h.kind === 'mov') { nMov++; if (knock.has(h.id)) gone++; } });
  const missing = gone / nMov;
  let total = 0;
  HEADS.forEach((h, i) => {
    if (off(h)) return;
    const e = 1 + eps[i];
    if (h.kind === 'mov') total += TOY.wMov * e * diff;
    else if (h.kind === 'neg') total -= TOY.wNeg * e * diff;
    else if (h.kind === 'bak') total += (TOY.wBakIdle + TOY.wBakComp * missing) * e * diff;
    else if (h.kind === 'oth') total += TOY.wOth * e * diff;
  });
  return total;
}
const F = (knock = [], patch = []) => {
  const k = new Set(knock), p = new Set(patch);
  let sum = 0;
  for (const eps of sentences()) sum += forward(eps, k, p);
  return sum / TOY.runs;
};
const outside = (C, K = []) => HEADS.map((h) => h.id).filter((id) => !C.includes(id) || K.includes(id));   // knock everything outside C, plus K

// best minimality score of head v in circuit C: the largest |F(C minus (K and v)) - F(C minus K)| over K = any union of the other
// classes, with or without v's classmates
function minimality(C, v) {
  const kind = HEADS.find((h) => h.id === v).kind;
  const kinds = [...new Set(C.map((id) => HEADS.find((h) => h.id === id).kind))].filter((k) => k !== kind);
  const mates = C.filter((id) => id !== v && HEADS.find((h) => h.id === id).kind === kind);
  let best = 0;
  for (let mask = 0; mask < 1 << kinds.length; mask++) {
    const base = [];
    kinds.forEach((k, j) => { if (mask >> j & 1) base.push(...C.filter((id) => HEADS.find((h) => h.id === id).kind === k)); });
    for (const K of [base, [...base, ...mates]]) best = Math.max(best, Math.abs(F(outside(C, [...K, v])) - F(outside(C, K))));
  }
  return best;
}

let storyMemo = null;
export function story() {
  if (storyMemo) return storyMemo;
  const base = F();
  const eff = (kinds, patchOnly = true) => ids(kinds).map((id) => { const f = F([], [id]); return { id, eff: base - f, pct: (base - f) / base }; });
  const movers = ids(['mov']), backs = ids(['bak']);
  const noMov = F(movers), noBoth = F([...movers, ...backs]);
  const fullC = F(outside(CIRCUIT)), naive = F(outside(NAIVE));
  const complC = Math.abs(F(outside(CIRCUIT, movers)) - F(movers)), complN = Math.abs(F(outside(NAIVE, movers)) - F(movers));
  const per = CIRCUIT.map((id) => ({ id, score: minimality(CIRCUIT, id), pct: minimality(CIRCUIT, id) / base }));
  const low = per.reduce((a, b) => (b.score < a.score ? b : a));
  const withFree = [...CIRCUIT, 'othA'];
  const free = minimality(withFree, 'othA');
  storyMemo = {
    base, direct: eff(['mov', 'neg', 'bak', 'oth']), inh: eff(['inh']), dup: eff(['dup']),
    one: { id: movers[0], F: F([movers[0]]) }, noMov: { F: noMov, drop: base - noMov, pct: (base - noMov) / base }, noBoth: { F: noBoth, pct: (base - noBoth) / base },
    faith: { C: { F: fullC, gap: Math.abs(base - fullC), pct: Math.abs(base - fullC) / base }, N: { F: naive, gap: Math.abs(base - naive), pct: Math.abs(base - naive) / base } },
    compl: { C: complC, N: complN, withoutK: { M: F(movers) } },
    minim: { per, low, free, freePct: free / base },
    heads: { gpt2: GPT2.layers * GPT2.heads, qwen: QW.layers * QW.heads, circuitShare: PAPER.nHeads / (GPT2.layers * GPT2.heads), grow: (QW.layers * QW.heads) / (GPT2.layers * GPT2.heads) },
    counts: { toy: HEADS.length, circuit: CIRCUIT.length, naive: NAIVE.length, movers: movers.length, backups: backs.length },
    kinds: { dup: ids(['dup']).length, inh: ids(['inh']).length, mov: movers.length, neg: ids(['neg']).length, bak: backs.length, oth: ids(['oth']).length },
  };
  return storyMemo;
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f2 = (x) => x.toFixed(2);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
const list = (a) => a.join(', ');
export const heads = list;

// The lines the Python cell prints, built from story() so the two cannot drift apart.
export function pyLines() {
  const s = story(), L = [];
  L.push(`mean logit difference F(M) = ${f2(s.base)} over ${TOY.runs} sentences, ${HEADS.length} heads`);
  s.direct.forEach((d) => L.push(`direct effect on the logits, ${d.id}: ${f2(d.eff)}`));
  s.inh.forEach((d) => L.push(`through the mover queries, ${d.id}: ${f2(d.eff)}`));
  s.dup.forEach((d) => L.push(`through the inhibitors' values, ${d.id}: ${f2(d.eff)}`));
  L.push(`knock out ${s.one.id} alone: F = ${f2(s.one.F)}`);
  L.push(`knock out all movers: F = ${f2(s.noMov.F)} (drop ${pct(s.noMov.pct)})`);
  L.push(`knock out movers and backups: F = ${f2(s.noBoth.F)}`);
  L.push(`faithfulness, full circuit: |F(M) - F(C)| = ${f2(s.faith.C.gap)} (${pct(s.faith.C.pct)} of F(M))`);
  L.push(`faithfulness, naive circuit: |F(M) - F(C)| = ${f2(s.faith.N.gap)} (${pct(s.faith.N.pct)} of F(M))`);
  L.push(`completeness, K = movers: full circuit ${f2(s.compl.C)}, naive circuit ${f2(s.compl.N)}`);
  L.push(`minimality, weakest head ${s.minim.low.id}: ${f2(s.minim.low.score)} (${pct(s.minim.low.pct, 1)} of F(M))`);
  L.push(`minimality, free rider othA added: ${f2(s.minim.free)} (${pct(s.minim.freePct, 1)} of F(M))`);
  return L;
}

export const FORMULA = {
  logitDiff: 'logit of IO minus logit of S',
  faith: '|F(M) - F(C)|', compl: '|F(C minus K) - F(M minus K)|', minim: '|F(C minus (K and v)) - F(C minus K)|',
};
export const EXPR = {
  gpt2: `${GPT2.layers} layers × ${GPT2.heads} heads = ${GPT2.layers * GPT2.heads} heads`,
  qwen: `${QW.layers} layers × ${QW.heads} heads = ${fmtInt(QW.layers * QW.heads)} heads`,
};

// ---- quotes: [text, file under sources/] ----
const P = 't9-ioi-circuit/arxiv-2211.00593.txt';
export const Q = {
  task: ['In IOI, sentences such as “When Mary and John went to the store, John gave a drink to” should be completed with “Mary”.', P],
  algorithm: ['1. Identify all previous names in the sentence (Mary, John, John). 2. Remove all names that are duplicated (in the example above: John). 3. Output the remaining name.', P],
  perf: ['Over 100,000 dataset examples, GPT-2 small has mean logit difference of 3.56 (IO predicted over S 99.3% of the time), and mean IO probability of 49%.', P],
  logitDiff: ['Logit difference measures the difference in logit value between the two names, where a positive score means the correct name (IO) has higher probability.', P],
  model: ['GPT-2 small is a decoder-only transformer with 12 layers and 12 attention heads per attention layer.', P],
  size: ['We discover a circuit of 26 attention heads–1.1% of the total number of (head, token position) pairs–that completes the bulk of this task.', P],
  classes: ['Our explanation encompasses 26 attention heads grouped into 7 main classes', P],
  pathPatch: ["Path patching replaces part of a model's forward pass with activations from a different input.", P],
  backwards: ['We found that it was easiest to uncover the circuit starting at the logits and working back step-by-step.', P],
  sweep: ['Specifically, patching 9.6, 9.9, and 10.0 causes a large drop (they thus contribute positively to the logit difference), while 10.7 and 11.10 cause a large increase (they contribute negatively to the logit difference).', P],
  hedge: ['We speculate that these Negative Name Mover Heads might help the model “hedge” so as to avoid high cross-entropy loss when making mistakes.', P],
  inhFound: ["Heads 7.3, 7.9, 8.6, 8.10 directly influence the Name Mover Heads' queries, causing a significant drop in logit difference through this path.", P],
  inhName: ['since their effect is to decrease attention to S1', P],
  dupRole: ['Duplicate Token Heads identify tokens that have already appeared in the sentence.', P],
  inhRole: ["S-Inhibition Heads remove duplicate tokens from Name Mover Heads' attention.", P],
  movRole: ['Name Mover Heads output the remaining name.', P],
  induction: ['Moreover, in the context we study, Induction Heads perform a different function compared to what was described in their original discovery.', P],
  backup: ['To our surprise, the circuit still worked (only 5% drop in logit difference).', P],
  dropout: ['We hypothesize that this compensation phenomenon is caused by the use of dropout during training.', P],
  meanAbl: ['replacing them with their average activation value across some reference distribution', P],
  zeroAbl: ['we find zero ablation to lead to noisy results in practice', P],
  criteria: ['These criteria are faithfulness (the circuit can perform the task as well as the whole model), completeness (the circuit contains all the nodes used to perform the task), and minimality (the circuit doesn\'t contain nodes irrelevant to the task).', P],
  incomplete: ['However, the third resulted in sets K that had high incompleteness score: up to 3.09 (87% of the original logit difference).', P],
  minimal: ['The importance of different nodes varies, but all have a nontrivial impact (at least 1% of the original logit difference).', P],
  fails: ['Our circuit shows significant improvements compared to a naïve (but faithful) circuit, but fails to pass the most challenging tests.', P],
  minSmall: ['the individual contribution of some attention heads is small', P],
  mlp: ['In all of our experiments, we do not intervene on MLPs, layer norms, or embedding matrices, focusing our investigation on understanding the attention heads.', P],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ioi: { label: 'Wang, Variengien, Conmy, Shlegeris and Steinhardt, Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593, v1)', url: 'https://arxiv.org/abs/2211.00593' },
  ioiHtml: { label: 'The same paper, arXiv HTML version (the text we saved)', url: 'https://arxiv.org/html/2211.00593' },
  gpt2: { label: 'GPT-2 config.json (n_layer, n_head), Hugging Face openai-community/gpt2', url: 'https://huggingface.co/openai-community/gpt2/blob/main/config.json' },
  qwen3Config: { label: 'Qwen3-8B config.json (num_hidden_layers, num_attention_heads)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when someone shows you a circuit for a behaviour of a language model and you want to judge it, or when you set out to find one.',
  rows: [
    { want: 'Pick a task that has one clear answer.', do: 'Choose a prompt family where two answers compete and a template makes many variants, so you can average. Measure the gap between the two answer logits, not only the probability.', check: 'The model must get the task right most of the time before any circuit is worth looking for.' },
    { want: 'Build a corrupted twin of every prompt.', do: 'Change the prompt so the cue the behaviour needs is gone but the grammar stays. Use it as the source for every patch.', check: 'Run the model on the twin: the gap between the answers should collapse.' },
    { want: 'Trace backwards from the logits.', do: 'Sweep every head for its direct effect on the logits, then repeat for the paths into the heads you found.', check: 'Keep a table of each sweep, so a head you missed shows up as a path that is still unexplained.' },
    { want: 'Look for backups before you trust a knockout.', do: 'Knock out a whole class of heads and sweep again.', check: 'If the behaviour survives, some other heads took the job over.' },
    { want: 'Report the circuit with its three checks.', do: 'State how the circuit did on faithfulness, completeness and minimality, and which test it failed.', check: 'A claim without a failed test is a claim nobody tried to break.' },
  ],
};

export const DEEPER = [
  { title: 'Interpretability in the Wild (arXiv 2211.00593)', url: SOURCES.ioi.url, why: 'The full circuit, every figure and the appendices on path patching, the backup heads and the templates.' },
  { title: 'GPT-2 config.json', url: SOURCES.gpt2.url, why: 'The layer and head counts that fix how big the search space is.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The same counts for the course model, to see how much bigger a head-by-head search gets.' },
];

export function quiz() {
  const s = story(), P_ = PAPER;
  return [
    { q: 'Why does the work trace from the logits backwards and not from the input forwards?',
      a: `The logits are where the behaviour shows. A head with a direct effect on them is easy to find with one sweep, and each head found tells you which earlier heads to patch next: "${say('backwards')}"` },
    { q: 'In our toy, knocking out all three movers changes the logit difference only a little. Does that show the movers do not matter?',
      a: `No. The backup heads take over: the toy's logit difference goes from ${f2(s.base)} to ${f2(s.noMov.F)}, a drop of ${pct(s.noMov.pct)}. Knock out the movers and the backups together and it falls to ${f2(s.noBoth.F)}. The paper saw the same pattern in GPT-2 small: "${say('backup')}"` },
    { q: 'What did the naive circuit in our toy get right, and what did it miss?',
      a: `It was faithful: its gap to the whole toy is ${f2(s.faith.N.gap)}, ${pct(s.faith.N.pct)} of the toy's logit difference. It was not complete: remove the movers from both, and the whole toy still scores ${f2(s.compl.withoutK.M)} while the naive circuit with the movers removed writes nothing, so the two differ by ${f2(s.compl.N)}. Our arithmetic on our own toy.` },
    { q: 'What does the minimality check catch that the other two do not?',
      a: `A head that is in the circuit but does no work. In the toy, adding one of the four idle heads gives it a best score of ${f2(s.minim.free)}, ${pct(s.minim.freePct, 1)} of the logit difference, while every real head scores at least ${pct(s.minim.low.pct, 1)}.` },
    { q: `The paper's circuit has ${P_.nHeads} heads out of ${EXPR.gpt2}. Is that a small circuit?`,
      a: `By heads it is ${pct(s.heads.circuitShare, 0)} of them (our arithmetic). The paper counts (head, token position) pairs and gets ${P_.pairsPct}% of them. Qwen3-8B has ${EXPR.qwen}, ${times(s.heads.grow)} as many as GPT-2 small.` },
  ];
}
