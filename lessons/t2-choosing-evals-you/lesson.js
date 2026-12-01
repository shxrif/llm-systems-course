// Lesson 2.22: choosing evals you can trust. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-choosing-evals-you.mjs fails if one is).
import {
  story, quiz, say, SIM, SOURCES, CHECKED, WORK, DEEPER, FORMULA, SHORT, fmtInt, pts,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const [n0, n1, n2] = SIM.ns, [r0, r1, r2] = SIM.seeds;
const per = (v) => `${v} of ${SIM.per}`;
const p = s.p, rep = s.rep;

const steps = [
  {
    short: 'The ruler', chapter: 'problem', title: 'A small run needs a ruler that can see small gaps',
    body: [
      `<p>Before a big training run, labs test changes on small runs, one at a time (the playbook's advice). Such a test is an <b>ablation</b>: same recipe, one thing changed. The result is read off <b>evals</b> (sets of test questions with known answers, scored automatically). Two recipes, A and B, are compared by their scores.</p>`,
      `<p>The Smol playbook's advice: "${say('pbFirst')}" Our version of the question: which tasks, which question format and how many repeats let a small run tell you that B is better than A?</p>`,
      `<p>We build a toy to find out, since in a toy we know the truth. Recipe B is truly a little better than A. We ask: in how many of ${SIM.per} tries does an eval put B above A? With one run each and ${fmtInt(SIM.demoN)} questions, at an early checkpoint (a saved copy of the model part way through training), it is ${per(p.cfEarly)} for cloze scoring, ${per(p.mcfEarly)} for letter choice and ${per(p.fgEarly)} for free-form answers. A coin gives ${per(s.coin)}. The three formats are explained further down.</p>`,
      `<p>These are toy numbers (our arithmetic, no real model). They show the pattern the sources describe in words: the same gap can be seen by one eval and invisible to another. As Miller (Adding Error Bars to Evals, a paper on the statistics of evals) puts it: "${say('milFund')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'An eval is an experiment. Its noise decides which gaps it can see.' },
    changes: [['+', 'a toy where B truly beats A']], metrics: chips('small runs', 'questions, repeats', 'a gap you can trust'),
    scene: () => barsCard('B ranked above A (early, toy)', [
      { label: 'cloze', v: p.cfEarly, text: per(p.cfEarly), color: COL.hit },
      { label: 'letter choice', v: p.mcfEarly, text: per(p.mcfEarly), color: COL.changed },
      { label: 'free-form', v: p.fgEarly, text: per(p.fgEarly), color: COL.changed },
    ], 'same gap, three rulers'),
  },
  {
    short: 'Four tests', chapter: 'concept', title: 'Four tests for a task, and why loss is not enough',
    body: [
      `<p>Loss (how surprised the model is by the next word) is the first thing to watch, but the playbook warns it can mislead: "${say('pbLoss')}" So small runs also use downstream tasks. The playbook, citing the FineTasks and FineWeb2 work, lists four tests for a good one.</p>`,
      `<p>"${say('pbMono')}" "${say('pbNoise')}" "${say('pbAbove')}" "${say('pbRank')}"</p>`,
      `<p>In short: the score rises with training, it does not jump between seeds (a <b>seed</b> is the starting random number of a run, so two seeds give two different runs of one recipe), it is above chance, and the order of recipes does not flip. The rest of this lesson turns each test into a number we can compute.</p>`,
    ],
    callout: { kind: 'tip', text: 'Rising, steady, above chance, same order: a task that fails one of these steers you wrong.' },
    changes: [['+', 'four tests for a task']], metrics: chips('before the run', 'a few small runs', 'a short list of tasks'),
    scene: () => textCard('Four tests for a task', [
      'monotonic: the score rises with training',
      'low noise: seeds agree',
      'above chance: not stuck at guessing',
      'ranking holds: the order does not flip',
    ], 'rise, agree, beat chance'),
  },
  {
    short: 'Question noise', chapter: 'concept', title: 'How far chance alone can move a score',
    body: [
      `<p>A score is the share of n questions answered right. Ask a different set of n questions and the share changes. The <b>standard error</b> (SE) measures that wobble: ${FORMULA.se}, where p is the share right. A ${SIM.ci}% range is ${FORMULA.ci}, the rule the Miller paper gives for its error bars.</p>`,
      `<p>The widest wobble is at a score of ${pts(SIM.half, 0)}%. There the SE is ${pts(s.seRows[0].se, 2)} points at ${fmtInt(s.seRows[0].n)} questions, ${pts(s.seRows[2].se, 2)} at ${fmtInt(s.seRows[2].n)} and ${pts(s.seRows[4].se, 2)} at ${fmtInt(s.seRows[4].n)} (our arithmetic). Four times the questions halves the SE.</p>`,
      `<p>To say two models differ, the gap must clear the combined wobble: ${FORMULA.gap}. At ${fmtInt(s.seRows[2].n)} questions that is ${pts(s.seRows[2].gap)} points. The paper's advice: "${say('milReport')}" It also notes why reports skip this: "${say('milSota')}"</p>`,
      `<p>One more point from the paper. When both models answer the same questions, you can compare question by question, which cuts the noise if the two agree on which questions are hard: "${say('milPaired')}" Our toy does not use this; it treats every score as a fresh draw, which is the cautious case.</p>`,
    ],
    callout: { kind: 'tip', text: 'Report the number of questions and the standard error beside every score.' },
    changes: [['+', 'error bars from n and p']], metrics: chips('every score', `SE ${pts(s.seRows[2].se, 2)} at ${fmtInt(s.seRows[2].n)}`, 'a range, not a point'),
    scene: () => tableCard('One score at one half (our arithmetic)', [['questions', 14, 'start'], ['SE', 190, 'end'], [`${SIM.ci}% range`, 300, 'end'], ['gap', 406, 'end']],
      s.seRows.map((r) => [fmtInt(r.n), pts(r.se, 2), `±${pts(r.half)}`, pts(r.gap)]), 'more questions, less wobble', 2),
  },
  {
    short: 'Seed noise', chapter: 'concept', title: 'Same recipe, different run, different score',
    body: [
      `<p>Questions are not the only source of noise. Train the same recipe twice with different seeds and you get two models. The playbook says what you want: "${say('pbNoise')}" And what to do when you can afford it: "${say('pbSeeds')}"</p>`,
      `<p>In our toy, each run has an <b>ability</b> (our made-up number for how far along it is). Each run's ability wobbles by ${pts(SIM.seedSd)} points (one standard deviation, a measure of spread). For cloze scoring that moves the score by ${pts(s.seedPts)} points. We trained one recipe ${SIM.demoRuns} times and scored each run on ${fmtInt(SIM.demoN)} questions at the last checkpoint with cloze scoring. The scores: ${s.demo.map((v) => pts(v)).join(', ')}. Highest minus lowest is ${pts(s.range)} points, from one recipe (our arithmetic on made-up numbers; each score also carries question noise, covered next).</p>`,
      `<p>Recipe B is better than A by only ${pts(s.cfFinal.gap)} points in this toy. A high-to-low spread of ${pts(s.range)} within one recipe is larger than that. One run per recipe cannot settle it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A gap smaller than the spread between seeds is not yet a finding.' },
    changes: [['+', 'run-to-run noise as a number']], metrics: chips('same recipe, new seed', `spread ${pts(s.range)} pts`, 'larger than the gap'),
    scene: () => barsCard('Five runs of one recipe (toy)', s.demo.map((v, i) => ({ label: `run ${i + 1}`, v, text: `${pts(v)}%`, color: COL.mixed })), 'one recipe, five scores'),
  },
  {
    short: 'Two noises', chapter: 'concept', title: 'Two noises add up, and only one shrinks with questions',
    body: [
      `<p>A score carries both noises: ${FORMULA.two}. Our toy's numbers for cloze at the last checkpoint, in points: the seed noise is ${pts(s.seedPts)}. The question noise is ${pts(s.cfSmall.q)} at ${fmtInt(n0)} questions, ${pts(s.cfMid.q)} at ${fmtInt(n1)} and ${pts(s.cfBig.q)} at ${fmtInt(n2)} (our arithmetic).</p>`,
      `<p>To compare two recipes you need the wobble of the gap between their scores, which is larger than the wobble of one score. At ${fmtInt(n1)} questions it is ${pts(s.cfMid.diffSd)} points against a true gap of ${pts(s.cfMid.gap)}. At ${fmtInt(n2)} questions it is ${pts(s.cfBig.diffSd)}: ten times the questions cut the question noise to ${pts(s.cfBig.q)}, but the seed noise stays.</p>`,
      `<p>Past a point, our toy says, questions buy little and runs buy more. Real values for seed noise depend on the model and task; only your own repeats can tell you.</p>`,
    ],
    callout: { kind: 'insight', text: 'Questions shrink question noise only. Seed noise needs more runs.' },
    changes: [['~', 'seed noise sets a floor']], metrics: chips('wobble of a gap', `${pts(s.cfMid.diffSd)} at ${fmtInt(n1)}`, `${pts(s.cfBig.diffSd)} at ${fmtInt(n2)}`),
    scene: () => tableCard('Cloze, last checkpoint, one run (points)', [['questions', 14, 'start'], ['seed', 170, 'end'], ['question', 280, 'end'], ['gap wobble', 406, 'end']],
      [s.cfSmall, s.cfMid, s.cfBig].map((x, i) => [fmtInt(SIM.ns[i]), pts(x.seed), pts(x.q), pts(x.diffSd)]), 'seed noise stays', 1),
  },
  {
    short: 'Repeats', chapter: 'concept', title: 'More runs of each recipe: how fast the picture clears',
    body: [
      `<p>Averaging several runs divides the seed noise: ${FORMULA.avg}. In the toy we ranked B against A ${SIM.trials} times per setting, each time training fresh runs (our arithmetic; a seeded simulation). The table counts, out of ${SIM.per} tries, how often B comes out above A when each recipe is run ${r0}, ${r1} or ${r2} times, scored with cloze at the last checkpoint.</p>`,
      `<p>With ${fmtInt(n1)} questions: ${p.mid1} with one run, ${p.mid3} with ${r1}, ${p.mid5} with ${r2}. With ${fmtInt(n0)} questions the gain from repeats is smaller (${p.small1} to ${p.small5}) because question noise is the big part. With ${fmtInt(n2)} questions: ${p.big1} to ${p.big5}.</p>`,
      `<p>Our reading: ${r2} runs of ${fmtInt(n1)} questions beats one run of ${fmtInt(n2)} questions (${p.mid5} against ${p.big1}), when seed noise is as large as question noise. The price is ${r2} training runs, not extra scoring, so it matters most when training is cheap, as in small ablations.</p>`,
    ],
    callout: { kind: 'tip', text: 'When runs are cheap, repeat them. Check the spread before you trust a gap.' },
    changes: [['+', 'average over seeds']], metrics: chips('per recipe', `${r2} runs of ${fmtInt(n1)}`, `${p.mid5} of ${SIM.per} ranked right`),
    scene: () => tableCard(`B ranked above A, of ${SIM.per} tries (toy)`, [['questions', 14, 'start'], [`${r0} run`, 210, 'end'], [`${r1} runs`, 310, 'end'], [`${r2} runs`, 406, 'end']],
      SIM.ns.map((n) => [fmtInt(n), ...SIM.seeds.map((k) => String(s.cells.find((c) => c.f === 'cf' && c.t === SIM.final && c.n === n && c.seeds === k).p))]), 'repeats can beat questions', 1),
  },
  {
    short: 'Formats', chapter: 'concept', title: 'The question format decides when a task starts to show signal',
    body: [
      `<p>The same questions can be asked three ways. <b>Cloze (CF)</b>: the model is not shown the options; we compare how likely each answer text is. <b>Letter choice (MCF)</b>: the options are in the prompt with A, B, C, D and the model picks a letter. <b>Free-form (FG)</b>: the model writes an answer and we score what it writes. These are the playbook's three formulations.</p>`,
      `<p>What the sources say. On small models: "${say('pbCfEarly')}". The playbook's choice: "${say('pbMcfLater')}" OLMES, an evaluation standard, uses both: "${say('olmesBoth')}" On free-form: "${say('pbFg')}" And for one benchmark: "${say('pbMmlu')}"</p>`,
      `<p>Our toy copies this in shape only. The curves are our assumptions: cloze rises from the start; letter choice sits at ${pts(s.byF.mcf.first, 0)}% (chance with four options) until ability passes a start point; free-form sits at zero until a later start point. With ${fmtInt(SIM.demoN)} questions and the SE from the question-noise step, a score is clearly above its floor at ${s.byF.cf.above} of ${s.ckpts} checkpoints for cloze, ${s.byF.mcf.above} for letter choice and ${s.byF.fg.above} for free-form (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'A task stuck at chance gives no signal, whatever its size.' },
    changes: [['+', 'three ways to ask a question']], metrics: chips('small base models', 'cloze scoring', `${s.byF.cf.above} of ${s.ckpts} above chance`),
    scene: () => tableCard('Toy score by checkpoint (percent)', [['format', 14, 'start'], ['first', 190, 'end'], ['last', 290, 'end'], ['above chance', 406, 'end']],
      s.curves.map((c) => [SHORT[c.f], pts(c.first), pts(c.last), `${c.above} of ${s.ckpts}`]), 'format sets the start', 0),
  },
  {
    short: 'Ranking', chapter: 'concept', title: 'Does the ranking hold early and late?',
    body: [
      `<p>The playbook's fourth test: "${say('pbRank')}" We measured it in the toy: one run of each recipe, ${fmtInt(SIM.demoN)} questions, the early checkpoint against the last.</p>`,
      `<p>Cloze ranks B above A in ${per(p.cfEarly)} tries early and ${per(p.cfFinal)} late. Letter choice: ${per(p.mcfEarly)} early (no better than a coin, since both recipes sit at chance) and ${per(p.mcfFinal)} late. Free-form: ${per(p.fgEarly)} early and ${per(p.fgFinal)} late.</p>`,
      `<p>Our reading: the format decides <i>when</i> an eval can see a gap. We did not show that one format is better late: the toy's late slopes are our choice (letter choice and free-form rise faster than cloze), so those late numbers follow from our assumption. What is solid is the early row: a task at its floor cannot rank anything. Add the letter format later, as the playbook did, and check its signal on your own runs.</p>`,
    ],
    callout: { kind: 'warn', text: 'A task at chance ranks recipes by luck. Drop it from early ablations.' },
    changes: [['~', 'early checkpoints need above-chance tasks']], metrics: chips('early checkpoint', `letters ${per(p.mcfEarly)}`, `cloze ${per(p.cfEarly)}`),
    scene: () => tableCard(`B ranked above A, of ${SIM.per} tries (toy)`, [['format', 14, 'start'], ['early', 250, 'end'], ['last', 406, 'end']],
      [['cloze', p.cfEarly, p.cfFinal], ['letter choice', p.mcfEarly, p.mcfFinal], ['free-form', p.fgEarly, p.fgFinal]].map(([a, b, c]) => [a, String(b), String(c)]), 'early signal needs cloze', 1),
  },
  {
    short: 'Resample, not cool', chapter: 'concept', title: 'Ask again, but keep the temperature',
    body: [
      `<p>Even for one model and one question, the answer can change from sample to sample (sampling uses chance, controlled by the <b>temperature</b> setting: low temperature makes the model pick its most likely answer almost every time). The Miller paper's first fix: "${say('milResample')}" If each question is answered K times, one of its worked examples (scores of right or wrong, question difficulty spread evenly) has the variance multiplied by ${FORMULA.factor}.</p>`,
      `<p>That gives a cut of ${s.ksMore.map((r) => `${pts(r.cut, 0)}% at K = ${r.k}`).join(', ')} (our arithmetic from that formula). The paper adds: "${say('milLimit')}" So a few repeats give most of the gain; many give little more.</p>`,
      `<p>The tempting shortcut is to lower the sampling temperature so that answers stop changing. The paper's example is a single-token true/false eval with question difficulty spread evenly: lowering it "${say('milThermo')}" Its advice: "${say('milThermoAdvice')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Answer each question a few times. Do not cool the model to hide the noise.' },
    changes: [['+', 'resample answers'], ['-', 'lowering temperature to cut noise']], metrics: chips('sampled answers', `${s.ksRows[3].k} answers per question`, `${pts(s.ksRows[3].cut, 0)}% less variance`),
    scene: () => barsCard('Variance cut by K answers (worked example)', s.ksMore.map((r) => ({ label: `K = ${r.k}`, v: r.cut, text: `${pts(r.cut, 0)}%`, color: COL.hit })), 'a few repeats, most gain'),
  },
  {
    short: 'Check the harness', chapter: 'concept', title: 'Check your harness and subsets before you trust them',
    body: [
      `<p>A <b>harness</b> is the code that formats prompts, runs the model and scores the answers. Small choices in it move scores a lot. OLMES (a standard for evals) says formatting choices matter a lot, quoting "${say('olmesFormat')}". For cloze scoring it also warns: "${say('olmesNorm')}" A token is a word piece, so a long answer has more of them and a lower total probability. The fix is to divide by length (length-normalise the scores).</p>`,
      `<p>The playbook's rule: "${say('pbReproduce')}" Run a model whose published score you know and see whether you get it. Its advice on speed: "${say('pbSmallSubsets')}" It used a subset itself: "${say('pbSubset')}"</p>`,
      `<p>A subset has a price, and you can price it. The Miller paper: "${say('milPower')}" Its formula serves "${say('milSubsample')}" (the Minimum Detectable Effect is the smallest true gap the eval can reliably detect). What we compute below is simpler, only the gap that clears the error bar (our arithmetic): with ${fmtInt(s.seRows[2].n)} questions the gap to call real is ${pts(s.seRows[2].gap)} points at a score of one half; with ${fmtInt(s.seRows[0].n)} it is ${pts(s.seRows[0].gap)}. Before you shrink an eval, ask whether the gap you want to see is bigger than that.</p>`,
    ],
    callout: { kind: 'tip', text: 'Reproduce a published score first, then shrink the eval with the error bar in view.' },
    changes: [['+', 'a reproduction test'], ['~', 'subsets with error bars']], metrics: chips('before the first run', 'one known model', 'a trusted harness'),
    scene: () => textCard('Before you trust an eval', [
      'reproduce a published score',
      'use small subsets, noise in view',
      'price a subset by its error bar',
      'keep prompts and scoring fixed',
    ], 'check, then shrink'),
  },
  {
    short: 'Reporting rules', chapter: 'concept', title: 'How to report a score: interval, paired gap, format range',
    body: [
      `<p>A score needs more than the number. <b>First, a confidence interval over questions.</b> This is the range the score would land in, ${SIM.ci}% of the time, if you drew a new set of questions. The rule is ${FORMULA.ci}. Our cloze score at the last checkpoint is ${pts(rep.p)}% on ${fmtInt(SIM.demoN)} questions. The SE is ${pts(rep.se, 2)} points, so we write ${pts(rep.lo)} to ${pts(rep.hi)} (our arithmetic).</p>`,
      `<p><b>Second, a paired comparison</b> when you set two models side by side. Both models answer the same questions, and you work on the difference per question. The paper: "${say('milPairedFree')}" It helps because both models tend to find the same questions hard. The <b>correlation</b> measures that: ${SIM.rhos[0]} means no link, and a higher value means the two models find the same questions hard. The paired SE is ${FORMULA.paired}. The paper's advice: "${say('milPairedRec')}"</p>`,
      `<p>In our toy, recipe B is ahead by ${pts(rep.gap)} points at the last checkpoint, with ${fmtInt(SIM.demoN)} questions. ${rep.pair.map((x) => `At correlation ${x.rho} the gap must beat ${pts(x.half)} points, and it ${x.clears ? 'does' : 'does not'}.`).join(' ')} The correlations are our assumption; you measure yours from the per-question scores.</p>`,
      `<p><b>Third, a range over prompt formats.</b> A <b>prompt format</b> is how the same question is written: separators, spacing, labels, the order of the options. Run one model in several formats that mean the same thing. Sclar and co-authors call best minus worst the <b>spread</b>: "${say('sclSpreadDef')}" They ask for this: "${say('sclSpread')}"</p>`,
      `<p>In our toy, ${rep.fmtCount} formats move the same cloze score from ${pts(rep.fmtLo)}% to ${pts(rep.fmtHi)}%, a spread of ${pts(rep.fmtSpread)} points. That is ${rep.fmtSpread > rep.gap ? 'larger' : 'smaller'} than the recipe gap. The shifts are our assumption, not a measurement. Their second finding bears on model comparisons: "${say('sclWeak')}" Our reading: run both models in the same set of formats, and say how far the order moves.</p>`,
    ],
    callout: { kind: 'tip', text: 'Give the interval, compare on the same questions, and show the range over formats.' },
    changes: [['+', 'an interval over questions'], ['+', 'a paired gap'], ['+', 'a range over formats']], metrics: chips('when you report', 'extra runs and formats', 'a range, not a point'),
    scene: () => textCard('Report a score with', [
      'interval: over the questions',
      'pairs: same questions for both',
      'range: over prompt formats',
      'say which formats you ran',
    ], 'a number with its spread'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'How to choose evals for a small run',
    body: [
      `<p>A short checklist, from this lesson's sources and our toy. <b>Tasks:</b> keep tasks that rise with training, are above chance at your checkpoints, and keep their order. <b>Format:</b> cloze for small base models; add letter choice when the model can use it; free-form only when the model already has the knowledge, since the playbook calls it too hard for short ablations. <b>Questions:</b> enough that the gap you care about is bigger than the error bar. <b>Repeats:</b> measure the seed spread; add runs when it is larger than the question noise.</p>`,
      `<p>In our toy, ${r2} runs of ${fmtInt(n1)} cloze questions ranked the better recipe first in ${per(p.mid5)} tries, against ${per(p.big1)} for one run of ${fmtInt(n2)}. These are toy numbers on made-up curves, not a run of any real model; the sizes of the real noises are yours to measure.</p>`,
      `<p>Next: a capstone, where you shape a small LLM (lesson 2.23).</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick tasks above chance, size the error bar, then repeat the runs.' },
    changes: [['+', 'a checklist for a small-run eval suite']], metrics: chips('small ablations', `${r2} runs of ${fmtInt(n1)}`, 'a gap you can read'),
    scene: () => textCard('Choosing evals you can trust', [
      'task: rising, above chance',
      'format: cloze first, letters later',
      'questions: error bar under the gap',
      'repeats: measure the seed spread',
    ], 'size the noise first'),
  },
];

export const lesson = {
  id: 't2-choosing-evals-you', number: '2.22', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Choosing evals you can trust',
  summary: `Which tasks, question formats and repeat counts give signals that small runs can use: error bars from the number of questions, seed noise, cloze against letter choice, and a toy where the truth is known.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.23 Capstone: shape a small LLM', nextHref: '#/2.23/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The four tests for a task', step: 2 },
    { text: 'Question noise and seed noise', step: 5 },
    { text: 'How many repeats', step: 6 },
    { text: 'Which format shows signal early', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-choosing-evals-you.py', import.meta.url), 'The toy: two recipes, eight checkpoints, three question formats. It prints the error bars, five runs of one recipe, how often B ranks above A for each format, number of questions and number of runs, and the effect of answering each question several times. Change the seed spread or the number of questions and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-choosing-evals-you/math.js'),
  },
};
