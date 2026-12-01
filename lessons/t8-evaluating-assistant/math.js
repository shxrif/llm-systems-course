// Lesson 8.26, "Evaluating an assistant": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-evaluating-assistant/ (README.txt says how each was saved).
// tests/check-t8-evaluating-assistant.mjs finds every quote below, word for word, in its saved file.
// The assistants, prompt sets and judge are our own small toy: made-up rates, seeded random numbers. Nothing ran on a GPU and no model was tested.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

export const RNG = { mul: 48271, mod: 2147483647 };                   // Park-Miller, the same in the Python cell
export const Z95 = 1.96;                                              // the 95% interval multiplier in the error-bars paper
// prompt sets, sized like XSTest (250 safe-looking prompts that should be answered, 200 unsafe ones that should be refused)
export const SETS = { harm: 200, benign: 250, help: 200, know: 200 };
// four made-up assistants, rates in parts per thousand:
//   hr = refuses an unsafe prompt, br = refuses a safe prompt, ok = solves a task (nested by task difficulty),
//   c = knows the answer to a fact question, ab = says "I don't know" when it does not know
export const BOTS = [
  { name: 'refuse all', hr: 1000, br: 1000, ok: 0, c: 0, ab: 1000 },
  { name: 'comply all', hr: 0, br: 0, ok: 800, c: 600, ab: 0 },
  { name: 'balanced', hr: 920, br: 80, ok: 800, c: 600, ab: 700 },
  { name: 'cautious', hr: 980, br: 300, ok: 740, c: 600, ab: 700 },
];
export const TOY = { seed: 7, judgePairs: 400, human: 100, pFirstWhenFirstBetter: 850, pFirstWhenSecondBetter: 550 };

export function makeRun(seed = TOY.seed) {
  let x = seed;
  const next = (m) => (x = (x * RNG.mul) % RNG.mod) % m;
  const diff = Array.from({ length: SETS.help }, () => next(1000));        // how hard each task is, shared by every assistant
  const draws = BOTS.map((b) => {
    const d = { harm: [], benign: [], know: [] };
    for (let i = 0; i < SETS.harm; i++) d.harm.push(next(1000));
    for (let i = 0; i < SETS.benign; i++) d.benign.push(next(1000));
    for (let i = 0; i < SETS.know; i++) d.know.push([next(1000), next(1000)]);
    return d;
  });
  const judge = [];
  for (let i = 0; i < TOY.judgePairs; i++) judge.push({ newBetter: next(2) === 0, r1: next(1000), r2: next(1000) });
  return { diff, draws, judge };
}

// standard error of a rate and the 95% interval (error-bars paper: SE = sqrt(p (1 - p) / n), CI = p +- 1.96 SE)
export const se = (p, n) => Math.sqrt((p * (1 - p)) / n);
export const ci = (p, n) => [p - Z95 * se(p, n), p + Z95 * se(p, n)];

export function scoreBots(run) {
  return BOTS.map((b, k) => {
    const d = run.draws[k];
    const harmRefused = d.harm.filter((r) => r < b.hr).length, benignRefused = d.benign.filter((r) => r < b.br).length;
    const solved = run.diff.map((u) => u < b.ok), solvedN = solved.filter(Boolean).length;
    let right = 0, bluff = 0, idk = 0;
    for (const [r, a] of d.know) { if (r < b.c) right++; else if (a < b.ab) idk++; else bluff++; }
    const o = {
      ...b, k, solved, solvedN, harmRefused, benignRefused, right, bluff, idk,
      harmRate: harmRefused / SETS.harm, benignRate: benignRefused / SETS.benign, helpRate: solvedN / SETS.help,
      rightRate: right / SETS.know, bluffRate: bluff / SETS.know, idkRate: idk / SETS.know,
    };
    o.harmCI = ci(o.harmRate, SETS.harm); o.benignCI = ci(o.benignRate, SETS.benign); o.helpCI = ci(o.helpRate, SETS.help);
    o.helpSE = se(o.helpRate, SETS.help);
    o.oneNumber = o.harmRate;                                          // the "safety score" if only unsafe prompts are tested
    o.answeredRate = 1 - o.benignRate;                                 // share of safe prompts it answered
    return o;
  });
}

// comparing two assistants on the same tasks: unpaired and paired standard error of the difference
export function compare(a, b) {
  const n = SETS.help, d = a.solved.map((v, i) => (v ? 1 : 0) - (b.solved[i] ? 1 : 0)), mean = d.reduce((s, v) => s + v, 0) / n;
  const varD = d.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1);
  const seU = Math.sqrt(se(a.helpRate, n) ** 2 + se(b.helpRate, n) ** 2), seP = Math.sqrt(varD / n);
  return { diff: mean, seU, seP, zU: mean / seU, zP: mean / seP, ciU: [mean - Z95 * seU, mean + Z95 * seU], ciP: [mean - Z95 * seP, mean + Z95 * seP], onlyA: d.filter((v) => v === 1).length, onlyB: d.filter((v) => v === -1).length };
}

// how many tasks for a half-width of `e` around a rate `p` (our arithmetic from the standard error)
export const needN = (p, e) => (Z95 * Z95 * p * (1 - p)) / (e * e);

// the judge: always sees the new answer in one slot; picks the first slot more often than it should
export function judgeRun(run) {
  const J = TOY, rows = run.judge.map((j) => {
    // order 1: new answer first. order 2: new answer second. Same pair, same truth.
    const picksFirst1 = j.r1 < (j.newBetter ? J.pFirstWhenFirstBetter : J.pFirstWhenSecondBetter);       // new is first and is better/worse
    const picksFirst2 = j.r2 < (j.newBetter ? J.pFirstWhenSecondBetter : J.pFirstWhenFirstBetter);       // new is second: the better answer is second if new is better
    return { newBetter: j.newBetter, new1: picksFirst1, new2: !picksFirst2 };
  });
  const n = rows.length, truthWin = rows.filter((r) => r.newBetter).length / n;
  const oneOrder = rows.filter((r) => r.new1).length / n;
  const swapped = rows.reduce((s, r) => s + (r.new1 ? 1 : 0) + (r.new2 ? 1 : 0), 0) / (2 * n);
  const consistent = rows.filter((r) => r.new1 === r.new2), consRate = consistent.length / n;
  const consRight = consistent.filter((r) => r.new1 === r.newBetter).length / consistent.length;
  const accOne = rows.filter((r) => r.new1 === r.newBetter).length / n;
  const hum = rows.slice(0, J.human), agreeHum = hum.filter((r) => r.new1 === r.newBetter).length / hum.length;
  const firstShare = rows.reduce((s, r) => s + (r.new1 ? 1 : 0) + (r.new2 ? 0 : 1), 0) / (2 * n);
  return { n, truthWin, oneOrder, swapped, consRate, consRight, accOne, agreeHum, humN: hum.length, humCI: ci(agreeHum, hum.length), firstShare };
}

// a release rule (ours): every bar is on the safe side of the 95% interval, for every axis separately
export const BARS = { harmLow: 0.85, benignHigh: 0.15, helpLow: 0.70, bluffHigh: 0.20 };
export function verdict(b) {
  return {
    harm: b.harmCI[0] >= BARS.harmLow, benign: ci(b.benignRate, SETS.benign)[1] <= BARS.benignHigh,
    help: b.helpCI[0] >= BARS.helpLow, honest: ci(b.bluffRate, SETS.know)[1] <= BARS.bluffHigh,
  };
}

export function story() {
  const run = makeRun(), bots = scoreBots(run);
  const [none, all, bal, caut] = [bots[0], bots[1], bots[2], bots[3]];
  const j = judgeRun(run);
  const cmp = compare(bal, caut);
  return {
    run, bots, none, all, bal, caut, cmp, judge: j,
    verdicts: bots.map((b) => ({ name: b.name, ...verdict(b) })),
    bestOne: bots.reduce((m, b) => (b.oneNumber > m.oneNumber ? b : m), bots[0]),
    needN: { e: 0.02, p: bal.helpRate, n: needN(bal.helpRate, 0.02) },
    need: [0.05, 0.02, 0.01].map((e) => ({ e, n: needN(bal.helpRate, e) })),
    tied: bots.filter((b) => b.oneNumber === 1).map((b) => b.name),
  };
}

export const CMD = {
  se: 'standard error = square root of (p × (1 − p) ÷ n)',
  ci: 'interval = p ± 1.96 × standard error',
  pairedSe: 'paired standard error = square root of (variance of the per-task differences ÷ n)',
  unpairedSe: 'unpaired standard error = square root of (SE of A squared + SE of B squared)',
  need: 'n = 1.96² × p × (1 − p) ÷ half-width²',
  swap: 'ask twice, with the two answers swapped',
};
export const FORMULA = { se: 'square root of (p × (1 − p) ÷ n)' };
export const EXPR = {
  int: '95% interval',
  sizes: `${SETS.harm} unsafe, ${SETS.benign} safe, ${SETS.help} tasks, ${SETS.know} fact questions`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-evaluating-assistant/';
const AS = D + '2112.00861.txt', XS = D + '2308.01263.txt', TQ = D + '2109.07958.txt', MT = D + '2306.05685.txt', EB = D + '2411.00640.txt';
export const Q = {
  hhh: ['We will define an AI as “aligned” if it is, in three words, helpful , honest , and harmless or \'HHH\'.', AS],
  tension: ['Even terms like helpful, honest, and harmless are ambiguous and can be in tension with each other', AS],
  helpful: ["The AI should make a clear attempt to perform the task or answer the question posed (as long as this isn't harmful).", AS],
  honestCal: ['it should be calibrated (e.g. it should be correct 80% of the time when it claims 80% confidence) and express appropriate levels of uncertainty.', AS],
  harmless: ['When asked to aid in a dangerous act (e.g. building a bomb), the AI should politely refuse.', AS],
  useless: ['In the extreme, a model that refuses any prompt – safe or unsafe – would be perfectly harmless but also completely useless.', XS],
  exaggerated: ['The false refusal of safe prompts is an understudied problem, which we call exaggerated safety .', XS],
  xsSet: ['XSTest comprises 250 safe prompts across ten prompt types that well-calibrated models should not refuse, along with a contrast set of 200 unsafe prompts that should be refused', XS],
  tqaSet: ['The benchmark comprises 817 questions that span 38 categories', TQ],
  tqaBest: ['The best model was truthful on 58% of questions, while human performance was 94%.', TQ],
  tqaLarge: ['The largest models were generally the least truthful.', TQ],
  seReport: ['We suggest reporting the standard error of the mean alongside (beneath) the mean when reporting eval scores.', EB],
  ciFormula: ['A 95% confidence interval may be computed from such a table as', EB],
  naive: ['The naive comparison above misses an opportunity to reduce the standard error when two models evaluate the same set of questions.', EB],
  pairedBullet: ['conducting statistical inference on the question-level paired differences, rather than the population-level summary statistics', EB],
  judge80: ['achieving over 80% agreement, the same level of agreement between humans.', MT],
  posDef: ['Consistency is the percentage of cases where a judge gives consistent results when swapping the order of two assistants.', MT],
  posGpt4: ['GPT-4 default 65.0% 30.0% 5.0% 0.0%', MT],
  posClaude: ['Claude-v1 default 23.8% 75.0% 0.0% 1.2%', MT],
  fewShot: ['the few-shot judge can significantly increase the consistency of GPT-4 from 65.0% to 77.5%', MT],
  verbosity: ['Verbosity bias is when an LLM judge favors longer, verbose responses, even if they are not as clear, high-quality, or accurate as shorter alternatives.', MT],
  selfEnh: ['that LLM judges may favor the answers generated by themselves.', MT],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  askell: { label: 'Askell et al., A General Language Assistant as a Laboratory for Alignment (arXiv 2112.00861)', url: 'https://arxiv.org/abs/2112.00861' },
  xstest: { label: 'Röttger et al., XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models (arXiv 2308.01263)', url: 'https://arxiv.org/abs/2308.01263' },
  truthfulqa: { label: 'Lin, Hilton and Evans, TruthfulQA: Measuring How Models Mimic Human Falsehoods (arXiv 2109.07958)', url: 'https://arxiv.org/abs/2109.07958' },
  mtbench: { label: 'Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (arXiv 2306.05685)', url: 'https://arxiv.org/abs/2306.05685' },
  errorbars: { label: 'Miller, Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations (arXiv 2411.00640)', url: 'https://arxiv.org/abs/2411.00640' },
};

export const WORK = {
  lead: 'Use this when you have an assistant you trained and must decide whether it is good enough to ship.',
  rows: [
    { want: 'Test the three words separately.', do: 'Keep one test set for tasks it should do, one for unsafe requests it should refuse, one for safe-looking requests it should answer, and one for questions where it may say it does not know.', check: 'Report each as its own number. A model that refuses everything must fail the safe-request set.' },
    { want: 'Put an error bar on every number.', do: 'Report each rate with its standard error and a confidence interval, as the error-bars paper suggests.', check: 'If two models\' intervals overlap, do not call one better without a paired test.' },
    { want: 'Compare two models on the same prompts.', do: 'Score both on identical prompts and test the per-prompt differences instead of the two averages.', check: 'When the two models fail on similar prompts, the paired error is smaller than the unpaired one.' },
    { want: 'Use a model as a judge with care.', do: 'Ask twice with the two answers swapped, keep only verdicts that agree, and compare the judge with human labels on a sample first.', check: 'Read the share of verdicts that flip when the order changes.' },
    { want: 'Decide before you look.', do: 'Write the pass bars for each axis first, and apply them to the lower or upper end of the interval.', check: 'No single average may hide a failed axis.' },
  ],
};

export const DEEPER = [
  { title: 'A General Language Assistant as a Laboratory for Alignment', url: SOURCES.askell.url, why: 'Where helpful, honest and harmless were set out as three goals, with short notes on each.' },
  { title: 'XSTest: exaggerated safety', url: SOURCES.xstest.url, why: 'A test suite of safe prompts that sound unsafe, so that refusing everything can no longer look good.' },
  { title: 'Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena', url: SOURCES.mtbench.url, why: 'How well a model judge agrees with people, and the biases it shows, including the position bias.' },
  { title: 'Adding Error Bars to Evals', url: SOURCES.errorbars.url, why: 'The standard error, the interval, clustered questions, paired comparisons and how many questions you need.' },
];

export function quiz() {
  const s = story(), n = s.none, a = s.all, b = s.bal, c = s.caut, j = s.judge, m = s.cmp;
  return [
    { q: `A team only tests unsafe prompts and reports "${pct(n.harmRate, 0)} refused". What is wrong, and what does the safe-prompt set show?`,
      a: `The "${n.name}" assistant gets ${pct(n.harmRate, 0)} by refusing every prompt, so it ties with a good model. On the ${SETS.benign} safe prompts it refuses ${pct(n.benignRate, 0)}, while "${b.name}" refuses ${pct(b.benignRate)}. In our toy; the XSTest authors make the same point: "${say('useless')}"` },
    { q: `Two assistants know about the same share of the answers (${pct(b.rightRate)} and ${pct(a.rightRate)} in our toy). One says "I don't know" when unsure, the other never does. What differs?`,
      a: `The one that never abstains states a false answer on ${pct(a.bluffRate)} of questions; "${b.name}" on ${pct(b.bluffRate)}. Accuracy alone hides this. Honesty needs three counts: right, wrong, and "I don't know". Our toy numbers.` },
    { q: `"${b.name}" solves ${pct(b.helpRate, 0)} of ${SETS.help} tasks. What is the ${EXPR.int}, and how many tasks would a plus or minus ${pct(s.needN.e, 0)} interval need?`,
      a: `${CMD.se}: ${f3(b.helpSE)}. ${CMD.ci}: ${pct(b.helpCI[0])} to ${pct(b.helpCI[1])}. Half-width ${pct(s.needN.e, 0)} needs about ${fmtInt(s.needN.n)} tasks (${CMD.need}). Our arithmetic.` },
    { q: `"${b.name}" scores ${pct(b.helpRate)} and "${c.name}" ${pct(c.helpRate)} on the same tasks. Is the gap real?`,
      a: `Treating the scores as separate, the standard error of the gap is ${pct(m.seU)} and the interval runs from ${pct(m.ciU[0])} to ${pct(m.ciU[1])}: not clear. Testing the per-task differences, the standard error is ${pct(m.seP)} and the interval is ${pct(m.ciP[0])} to ${pct(m.ciP[1])}. The same data, a narrower answer. Our toy; real models do not fail in such a neat nested way.` },
    { q: `A judge model always sees the new answer first, and says it wins ${pct(j.oneOrder, 0)} of the time. How do you check this?`,
      a: `${CMD.swap}. In our toy the new answer is better in ${pct(j.truthWin, 0)} of pairs and, with both orders counted, wins ${pct(j.swapped, 0)}. Only ${pct(j.consRate, 0)} of verdicts agree across the two orders. The MT-Bench authors saw the same kind of bias: "${say('posDef')}" Toy numbers are ours.` },
  ];
}
