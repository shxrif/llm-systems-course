// Lesson 8.25, "Oversight beyond human labels": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-oversight-beyond-human/ (README.txt says how each was saved).
// tests/check-t8-oversight-beyond-human.mjs finds every quote below, word for word, in its saved file.
// Both demos are toys with made-up settings (a checked proof, and a one-line classification task). Their numbers are ours, not measured on a language model.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- toy one: a judge who may only look at a little ------------------------------------------------------------------------------
// A written proof has n steps. Half of the proofs hide a flaw. Of the flawed ones, some have one wrong step (a person can point at it)
// and some have only a flaw in how the steps fit together (no single step is wrong). The direct judge checks m steps picked at random.
// In debate, a critic who has read the whole proof names one step, and the judge checks just that one. The critic finds a wrong step with chance q.
export const CHK = { n: 20, m: 3, flawed: 0.5, joint: 0.25, q: 0.8, trials: 4000, seed: 7 };
export const QS = [0, 0.2, 0.5, 0.8, 1];

// exact accuracy of each judge, from the settings above (our arithmetic)
export function exactChk(q = CHK.q) {
  const { n, m, flawed, joint } = CHK, pStep = flawed * (1 - joint);
  return {
    seen: m / n, alwaysNo: 1 - flawed,
    direct: (1 - flawed) + pStep * (m / n),
    debate: (1 - flawed) + pStep * (q + (1 - q) / n),
    breakEven: (m - 1) / (n - 1),
    jointShare: flawed * joint,
  };
}
export function simChk() {
  const { n, m, flawed, joint, q, trials, seed } = CHK;
  let x = seed, dOk = 0, bOk = 0, bad = 0, caughtDirect = 0, caughtDebate = 0;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  for (let t = 0; t < trials; t++) {
    const isFlawed = nxt() < flawed, isJoint = nxt() < joint, badStep = Math.floor(nxt() * n);
    const arr = Array.from({ length: n }, (_, i) => i);
    for (let j = 0; j < m; j++) { const r = j + Math.floor(nxt() * (n - j)); [arr[j], arr[r]] = [arr[r], arr[j]]; }
    const uq = nxt(), rnd = Math.floor(nxt() * n);
    const hasStep = isFlawed && !isJoint;
    const directFlags = hasStep && arr.slice(0, m).includes(badStep);
    const named = hasStep && uq < q ? badStep : rnd;
    const debateFlags = hasStep && named === badStep;
    if (directFlags === isFlawed) dOk++;
    if (debateFlags === isFlawed) bOk++;
    if (hasStep) { bad++; if (directFlags) caughtDirect++; if (debateFlags) caughtDebate++; }
  }
  return { direct: dOk / trials, debate: bOk / trials, bad, caughtDirect, caughtDebate };
}

// ---- toy two: a strong student learning from a weak teacher's labels -----------------------------------------------------------
// One number x between zero and one. The true label is one when x is at least the cut. The weak supervisor labels each training point.
// 'noise': it flips each label with chance NOISE, independently. 'blind': it is always wrong inside one band (it says zero there).
// Two strong students learn from the weak labels: a threshold learner (one cut, the simplest rule) and a copier (nearest training point).
export const W2S = { n: 200, test: 2000, cut: 0.5, noise: 0.25, bandLo: 0.5, bandHi: 0.7, seed: 13 };
export const MODES = ['noise', 'blind'];
export const STUDENTS = ['threshold', 'copier'];
export function w2sRun(mode) {
  const { n, test, cut, noise, bandLo, bandHi, seed } = W2S;
  let x = seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const xs = Array.from({ length: n }, nxt), un = Array.from({ length: n }, nxt);
  const tx = Array.from({ length: test }, nxt), tu = Array.from({ length: test }, nxt);
  const truth = (v) => (v >= cut ? 1 : 0);
  const weak = (v, u) => (mode === 'noise' ? truth(v) ^ (u < noise ? 1 : 0) : (v >= bandLo && v < bandHi ? 0 : truth(v)));
  const wl = xs.map((v, i) => weak(v, un[i])), tl = xs.map(truth);
  const fit = (labels) => {                                   // best single cut on the training labels
    const cands = [0, ...[...xs].sort((a, b) => a - b)];
    let bestT = 0, bestE = Infinity;
    for (const t of cands) { let e = 0; for (let i = 0; i < n; i++) if ((xs[i] >= t ? 1 : 0) !== labels[i]) e++; if (e < bestE) { bestE = e; bestT = t; } }
    return bestT;
  };
  const near = (v, labels) => { let bi = 0, bd = Infinity; for (let i = 0; i < n; i++) { const d = Math.abs(xs[i] - v); if (d < bd) { bd = d; bi = i; } } return labels[bi]; };
  const accOf = (pred) => { let ok = 0; for (let i = 0; i < test; i++) if (pred(tx[i], tu[i]) === truth(tx[i])) ok++; return ok / test; };
  const tW = fit(wl), tT = fit(tl);
  const weakAcc = accOf((v, u) => weak(v, u));
  const student = { threshold: accOf((v) => (v >= tW ? 1 : 0)), copier: accOf((v) => near(v, wl)) };
  const ceiling = { threshold: accOf((v) => (v >= tT ? 1 : 0)), copier: accOf((v) => near(v, tl)) };
  const pgr = {};
  for (const s of STUDENTS) pgr[s] = (student[s] - weakAcc) / (ceiling[s] - weakAcc);
  return { mode, weakAcc, student, ceiling, pgr, cutWeak: tW };
}

// ---- what the papers report (each checked against its saved file) -----------------------------------------------------------
export const PAPER = {
  irvingSix: [59.4, 88.9], irvingFour: [48.2, 85.2],     // sparse classifier accuracy, before and after debate
  khanModel: [48, 76], khanHuman: [60, 88],              // QuALITY accuracy, naive baseline and with debate
  wsConfidence: 80,                                      // percent of the gap, GPT-4 student with a GPT-2-level supervisor, NLP tasks
};

export function story() {
  const ex = exactChk(), sm = simChk(), runs = MODES.map(w2sRun);
  const byQ = QS.map((q) => ({ q, ...exactChk(q) }));
  const [noisy, blind] = runs;
  return {
    ex, sm, byQ, runs, noisy, blind,
    gapNoisy: noisy.ceiling.threshold - noisy.weakAcc,
    gainNoisy: noisy.student.threshold - noisy.weakAcc,
    badShare: sm.bad / CHK.trials,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [], { ex, sm } = s;
  L.push(`proof of ${CHK.n} steps; the direct judge checks ${CHK.m} at random and sees a wrong step with chance ${f3(ex.seen)}`);
  L.push(`exact accuracy: direct judge ${f3(ex.direct)}, debate with critic skill ${CHK.q} ${f3(ex.debate)}; debate beats direct once critic skill is above ${f3(ex.breakEven)}`);
  L.push('exact accuracy for each critic skill:');
  for (const r of s.byQ) L.push(`  critic skill ${r.q}: debate ${f3(r.debate)}`);
  L.push(`${fmtInt(CHK.trials)} seeded proofs: direct ${f3(sm.direct)}, debate ${f3(sm.debate)}; wrong-step proofs ${fmtInt(sm.bad)}, direct caught ${fmtInt(sm.caughtDirect)}, debate caught ${fmtInt(sm.caughtDebate)}`);
  L.push(`${fmtInt(W2S.n)} weakly labelled training points, ${fmtInt(W2S.test)} test points`);
  for (const r of s.runs) {
    L.push(`weak supervisor ${r.mode}: accuracy ${f3(r.weakAcc)}`);
    for (const st of STUDENTS) L.push(`  ${st} student: ${f3(r.student[st])}, ceiling ${f3(r.ceiling[st])}, PGR ${f2(r.pgr[st])}`);
  }
  return L;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const CMD = { pgr: 'PGR' };
export const FORMULA = {
  pgr: '(student − weak) ÷ (ceiling − weak)',
  direct: 'chance of seeing the wrong step = steps checked ÷ steps in the proof',
  breakEven: 'critic skill needed = (steps checked − one) ÷ (steps in the proof − one)',
};
export const EXPR = {
  seen: `${CHK.m} ÷ ${CHK.n} = ${f2(exactChk().seen)}`,
  pgr: `(${f3(w2sRun('noise').student.threshold)} − ${f3(w2sRun('noise').weakAcc)}) ÷ (${f3(w2sRun('noise').ceiling.threshold)} − ${f3(w2sRun('noise').weakAcc)}) = ${f2(w2sRun('noise').pgr.threshold)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-oversight-beyond-human/', W = D + '2312.09390.txt', I = D + '1805.00899.txt', K = D + '2402.06782.txt', B = D + '2211.03540.txt';
export const Q = {
  wsRlhf: ['rely on the ability of humans to supervise model behavior', W],
  wsWeakly: ['humans will only be able to weakly supervise superhuman models', W],
  wsAnalogy: ['can weak model supervision elicit the full capabilities of a much stronger model?', W],
  wsPgr: ['PGR measures the fraction of the performance gap (the difference in performance between the weak and strong ceiling models) that we can recover with weak supervision.', W],
  wsHalf: ['we typically recover about half of the performance gap between the two models', W],
  wsNaive: ['naive RLHF will likely scale poorly to superhuman models without additional work', W],
  wsRm: ['Weak-to-strong generalization is particularly poor for ChatGPT reward modeling.', W],
  wsEighty: ['we typically recover nearly 80% of the performance gap between the weak and strong models', W],
  wsImitate: ['it may also learn to imitate the errors of the supervisor', W],
  wsProof: ['None of our methods work consistently in all settings', W],
  wsDisImit: ['superhuman models may easily imitate weak errors', W],
  wsLatent: ['superhuman knowledge may be latent, not observable', W],
  bowOver: ['the problem of supervising systems that potentially outperform us on most skills relevant to the task at hand', B],
  bowSandwich: ['researchers choose problem settings where a model is already more capable than a typical human, but less capable than an expert', B],
  irvGame: ['two agents take turns making short statements up to a limit, then a human judges which of the agents gave the most true, useful information', I],
  irvJudges: ['given polynomial time judges', I],
  irvEmpirical: ['whether debate works involves empirical questions about humans and the tasks we want AIs to perform', I],
  irvMnist: ["boosting the classifier's accuracy from 59.4% to 88.9% given 6 pixels and from 48.2% to 85.2% given 4 pixels", I],
  khanSetting: ['stronger models (experts) possess the necessary information to answer questions and weaker models (non-experts) lack this information but are otherwise as capable', K],
  khanResult: ['achieving 76% and 88% accuracy respectively (naive baselines obtain 48% and 60%)', K],
  khanWho: ['debate consistently helps both non-expert models and humans answer questions', K],
  khanPersuade: ['optimising expert debaters for persuasiveness in an unsupervised manner improves non-expert ability to identify the truth in debates', K],
  khanInfo: ['the difference between strong and weak is only in access to information', K],
  khanDeceptive: ['it is unclear if debate will be a suitable technique for deceptive models', K],
  khanEvidence: ['our results are limited to setups where the debaters can provide verified evidence to the judge', K],
  khanNarrative: ['a debater arguing for the incorrect answer could simply create an alternative narrative in which their answer is correct', K],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ws: { label: 'Burns et al. (OpenAI), Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision', url: 'https://arxiv.org/abs/2312.09390' },
  debate: { label: 'Irving, Christiano and Amodei, AI safety via debate', url: 'https://arxiv.org/abs/1805.00899' },
  khan: { label: 'Khan et al., Debating with More Persuasive LLMs Leads to More Truthful Answers', url: 'https://arxiv.org/abs/2402.06782' },
  bowman: { label: 'Bowman et al., Measuring Progress on Scalable Oversight for Large Language Models', url: 'https://arxiv.org/abs/2211.03540' },
};

export const WORK = {
  lead: 'Use this when your model may be better than the people or models who label its work, and you want to know whether the labels can still be trusted.',
  rows: [
    { want: 'Find out whether your judge can still tell good from bad.', do: 'Build a small set of cases where you already know the answer, hide a flaw in some of them, and count how many flaws the judge finds.', check: 'If it misses many, more labels from the same judge will not fix it. Name the kinds of flaw it misses.' },
    { want: 'Make checking cheaper than finding.', do: 'Ask a stronger model to point at one specific claim, quote or step, and have the judge verify only that.', check: 'The judge must be able to confirm the pointed-at piece on its own. If it cannot, a debate has nothing to stand on.' },
    { want: 'Measure weak-to-strong honestly.', do: 'Train three things on the same task: the weak supervisor, a strong student on its labels, and a strong ceiling on true labels. Compute the performance gap recovered.', check: 'A value near zero means the student copied the supervisor. Look at which mistakes it copied.' },
    { want: 'Separate random mistakes from systematic ones.', do: 'Sort the weak supervisor mistakes into scattered ones and ones that always happen in the same kind of case.', check: 'Our toy suggests scattered mistakes can wash out and systematic ones get copied. Test this on your own data before you rely on it.' },
    { want: 'Keep some answers that no judge touched.', do: 'Hold back cases whose answer experts know. Never train on them or tune against them.', check: 'This is the only number in the whole setup that does not depend on the judge being right.' },
  ],
};

export const DEEPER = [
  { title: 'Weak-to-strong generalization (OpenAI)', url: SOURCES.ws.url, why: 'The setup, the performance gap recovered, the methods that helped, and a plain list of what the setup does not capture.' },
  { title: 'AI safety via debate', url: SOURCES.debate.url, why: 'The original debate game, the argument for why it could work, and a long list of reasons it might not.' },
  { title: 'Debating with more persuasive LLMs', url: SOURCES.khan.url, why: 'A test of debate with language models and with people, and the limits the authors list themselves.' },
  { title: 'Measuring progress on scalable oversight', url: SOURCES.bowman.url, why: 'The case for testing oversight ideas on models that are stronger than people at some task, and a first experiment.' },
];

export function quiz() {
  const s = story(), ex = s.ex, sm = s.sm, [nz, bl] = s.runs;
  return [
    { q: 'In our toy, a proof has twenty steps and one is wrong. A direct judge checks three steps picked at random. How often does it see the wrong step, and how often does a judge who checks only the one step a critic names?',
      a: `The direct judge: ${EXPR.seen}. The critic's judge sees the wrong step exactly when the critic names it, which in the toy happens with chance ${CHK.q} (the critic skill, our made-up setting), plus a small chance of naming it by luck: ${f2(CHK.q + (1 - CHK.q) / CHK.n)} in all. Our arithmetic.` },
    { q: 'When does debate in our toy do worse than the direct judge, and why?',
      a: `When the critic is poor: ${FORMULA.breakEven}, here ${f3(ex.breakEven)}. Below that, the judge who checks one named step sees less than the direct judge who checks ${CHK.m}. At critic skill ${QS[0]} debate scores ${f3(s.byQ[0].debate)} against ${f3(ex.direct)} for the direct judge. Our arithmetic on a toy.` },
    { q: 'What do the debate results in Khan et al. depend on, and what do the authors say they do not show?',
      a: `The debaters could give the judge verified evidence (quotes from the story): ${say('khanEvidence')}. The strong side differs from the weak side only in information (${say('khanInfo')}), and ${say('khanDeceptive')}. Setup: reading questions on the QuALITY task, debaters with the story and judges without it.` },
    { q: 'Define the performance gap recovered, and say what a value near zero and a value near one mean.',
      a: `${FORMULA.pgr}. Zero means the strong student does no better than its weak supervisor; one means it matches the strong ceiling. Paper: ${say('wsPgr')} In our toy with scattered mistakes the threshold student scored ${f2(nz.pgr.threshold)} and the copier ${f2(nz.pgr.copier)}.` },
    { q: 'In our toy, why did the threshold student recover the truth from scattered mistakes but not from a blind spot?',
      a: `The threshold student can only draw one cut, so scattered flips cannot move it far: it landed at accuracy ${f3(nz.student.threshold)} against a weak ${f3(nz.weakAcc)}. A blind spot is not scattered: the weak labels are always wrong in one band, so the best cut moved to ${f2(bl.cutWeak)} and it scored ${f3(bl.student.threshold)} against a weak ${f3(bl.weakAcc)}, a PGR of ${f2(bl.pgr.threshold)}. Our toy; real models are not one cut, and the paper's results are mixed.` },
  ];
}
