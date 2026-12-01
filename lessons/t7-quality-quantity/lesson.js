// Lesson 7.12: Quality vs quantity. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-quality-quantity.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, FWD, LEED, PHID, MUED, DEMO,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3, big, pct, sci, keep,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it applies'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const rows = s.rows;
const keepRow = (r) => [keep(r.f), f3(r.meanQ), pct(r.good), f1(r.epochs)];

const steps = [
  {
    short: 'Same compute', chapter: 'problem', title: 'Less data, same bill',
    body: [
      `<p>A <b>pool</b> is the set of text you pick training data from. A <b>filter</b> scores each document and drops the low scorers. FineWeb is a pool of ${big(FWD.raw)} tokens from ${FWD.snaps} Common Crawl snapshots; its authors then built FineWeb-Edu by keeping only text a classifier rated as educational: ${big(FWD.edu)} tokens. The paper says: "${say('fwEdu')}"</p>`,
      `<p>Kept share: ${raw(EXPR.keepEdu)} = ${pct(s.keepEdu)} (our arithmetic). So the question for this lesson: if a run can only afford a fixed number of training tokens, is it better to draw them from the big pool or from the small clean one? And when does the small pool run out?</p>`,
      `<p>Running example for this track: a fixed training budget, split between how many tokens and how clean they are. We reuse the budget formula ${raw(FORMULA.flops)} from lesson 7.4.</p>`,
    ],
    callout: { kind: 'insight', text: 'Filtering changes which tokens you train on, not how many you can afford.' },
    changes: [['-', `drop most of the pool (keep ${pct(s.keepEdu)})`], ['+', 'same tokens trained, cleaner ones']],
    metrics: chips('a web-scale pool', 'most of it dropped', `${pct(s.keepEdu)} kept`),
    scene: () => barsCard('Pool size in tokens', [
      { label: 'FineWeb', v: FWD.raw, text: big(FWD.raw), color: COL.changed },
      { label: 'FineWeb-Edu', v: FWD.edu, text: big(FWD.edu), color: COL.hit },
    ], 'a smaller pool'),
  },
  {
    short: 'A fair test', chapter: 'concept', title: 'What a fair test looks like',
    body: [
      `<p>A fair test changes only the data. Such a test is called an ablation: you swap one thing and see what changes. The FineWeb authors describe theirs: "${say('fwSetup')}"</p>`,
      `<p>Their larger run: "${say('fwLarge')}". The compute of that run is ${raw(FORMULA.flops)} = ${raw(EXPR.abl)} = ${sci(s.ablC)} floating-point operations (FLOPs; our arithmetic with our shorthand for compute). It is the same number whichever pool the tokens came from.</p>`,
      `<p>That is why this kind of test is the one to look for: both sides pay the same bill, so a difference in score is a difference in data. A test where the clean side also trained on fewer tokens, or fewer GPU hours, proves something else.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same model, same tokens trained, different data: that is the test.' },
    changes: [['~', 'hold size and tokens trained equal'], ['~', 'change only the pool']],
    metrics: chips('the FineWeb ablation', `${sci(s.ablC)} FLOPs`, 'same for both pools'),
    scene: () => textCard('A same-compute test', [
      `model: ${big(FWD.N)} parameters`,
      `tokens trained: ${big(FWD.D)}`,
      `compute: ${sci(s.ablC)} FLOPs (our arithmetic)`,
      'only the pool changes',
    ], 'one change'),
  },
  {
    short: 'The result', chapter: 'concept', title: 'What the clean pool gave',
    body: [
      `<p>On that run the paper reports: "${say('fwGain')}" The paper calls these educational benchmarks; MMLU is a multiple-choice exam of school and college subjects, ARC is a set of grade-school science questions. Our check of the arithmetic: ${pct(FWD.mmluTo / FWD.mmluFrom - 1)} and ${pct(FWD.arcTo / FWD.arcFrom - 1)}.</p>`,
      `<p>A second view of the same effect, from the paper's MMLU comparison figure (its caption does not give the model size or the full setup): "${say('fwMmlu')}" Our division: ${raw(EXPR.matrix)} = ${f1(s.matrix)} times the tokens for a similar MMLU score. Matrix is another open dataset (the paper compares against its English Common Crawl part), so this is a comparison of two datasets, not of one dataset before and after filtering.</p>`,
      `<p>The setup is one model size and one family of tests. We only have this one setup, so we do not claim these gaps hold for other sizes or for other tests.</p>`,
    ],
    callout: { kind: 'insight', text: 'At equal compute the filtered pool scored higher on knowledge tests.' },
    changes: [['+', `MMLU ${FWD.mmluFrom}% to ${FWD.mmluTo}%`], ['+', `ARC ${FWD.arcFrom}% to ${FWD.arcTo}%`]],
    metrics: chips(`${big(FWD.N)} model`, 'same tokens trained', `MMLU ${FWD.mmluFrom}% to ${FWD.mmluTo}%`),
    scene: () => tableCard('FineWeb to FineWeb-Edu, same compute', [['test', 14, 'start'], ['FineWeb', 250, 'end'], ['Edu', 406, 'end']], [
      ['MMLU', `${FWD.mmluFrom}%`, `${FWD.mmluTo}%`],
      ['ARC', `${FWD.arcFrom}%`, `${FWD.arcTo}%`],
    ], 'cleaner won', 1),
  },
  {
    short: 'Filter cost', chapter: 'concept', title: 'The filter is not free',
    body: [
      `<p>FineWeb-Edu's filter is a classifier trained on labels from a large model: "${say('fwAnnot')}" for educational value. Running it over the pool cost real GPU time: "${say('fwGpu')}"</p>`,
      `<p>Our division: ${big(FWD.raw)} tokens over ${fmtInt(FWD.gpuHours)} GPU hours is ${big(s.perGpuHour)} tokens per GPU hour. Our reading: the cost is paid once per pool, not once per training run, so every model that uses the pool shares it.</p>`,
      `<p>That is the real accounting: training compute is the same, and the filter is an extra bill on top. We do not convert it to dollars; that needs a price and a utilisation figure we have not sourced (lesson 7.9 covers how).</p>`,
    ],
    callout: { kind: 'warn', text: 'Same training compute does not mean zero cost: the scorer ran too.' },
    changes: [['+', `scoring: ${fmtInt(FWD.gpuHours)} H100 GPU hours, once`]],
    metrics: chips('the classifier', `${fmtInt(FWD.gpuHours)} GPU hours`, 'paid once per pool'),
    scene: () => textCard('What the filter costs', [
      `labels from a large model: ${fmtInt(FWD.annot)} pages`,
      `scoring the pool: ${fmtInt(FWD.gpuHours)} H100 GPU hours`,
      `speed: ${big(s.perGpuHour)} tokens per GPU hour`,
      'paid once, used by every run',
    ], 'an extra bill'),
  },
  {
    short: 'What it drops', chapter: 'concept', title: 'Cleaner can mean narrower',
    body: [
      `<p>A filter keeps what its scorer likes. The authors found the threshold has a price: they chose "${say('fwThr')}". HellaSwag is a common-sense multiple-choice test. The cut-off is a score from zero to five that the classifier gives each page; higher keeps less.</p>`,
      `<p>The domain check shows the same trade: "${say('fwDomain')}" (perplexity is how surprised a model is by text; lower means less surprise.) Our reading: a pool can be better for exams and worse for broad web text.</p>`,
      `<p>Not every cleaning step helped either. On global deduplication the authors report: "${say('fwDedup')}" Our reading: more cleaning is a set of separate bets, each to be tested, not one dial to turn up.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the filter by the tests you care about, then check the tests you did not pick it for.' },
    changes: [['~', 'a higher cut-off keeps less and shifts what is kept']],
    metrics: chips('the cut-off', 'one score per page', `cut-off ${FWD.thr}`),
    scene: () => textCard('What a stricter filter trades', [
      'better: exam-style knowledge tests',
      'better: Wikipedia and code coverage',
      'worse: broad web text, some other tests',
      'check both sides before you commit',
    ], 'a trade'),
  },
  {
    short: 'Duplicates', chapter: 'concept', title: 'Duplicates: cheap to remove',
    body: [
      `<p>The cheapest kind of cleaning is removing text that appears many times. Lee et al. measured it: "${say('leeShare')}". So between ${LEED.c4}% and ${LEED.news}% of the examples were near copies of another, and removing them leaves the rest.</p>`,
      `<p>The paper's claim: "${say('leeAbs')}" Note what is claimed: less memorised text and fewer steps to reach the same accuracy, not a lower loss on every test.</p>`,
      `<p>And a caveat in the same paper: "${say('leePpl')}" Our reading: a validation example that also sits in the training set is easier for a model that trained on it, so the model trained on the original data scores better there. Dropping the copies removes that advantage; that is partly the point, since it was not skill.</p>`,
    ],
    callout: { kind: 'insight', text: 'Removing copies throws away little and removes a shortcut.' },
    changes: [['-', `${LEED.c4}% to ${LEED.news}% of examples were near copies`], ['+', 'less memorised text']],
    metrics: chips('web datasets', `${LEED.c4}% to ${LEED.news}%`, 'less memorising'),
    scene: () => barsCard('Near duplicates found', [
      { label: 'C4', v: LEED.c4, text: `${LEED.c4}%`, color: COL.hit },
      { label: 'RealNews', v: LEED.news, text: `${LEED.news}%`, color: COL.changed },
    ], 'a small share'),
  },
  {
    short: 'Repeats', chapter: 'concept', title: 'Where a small pool runs out',
    body: [
      `<p>Keep too little and the budget needs more than one pass over the pool. A pass is called an <b>epoch</b>: ${raw(FORMULA.epochs)}. Muennighoff et al. measured what repeats are worth, in runs of models up to ${MUED.params} billion parameters and up to ${MUED.tokens} billion training tokens: "${say('mueFour')}." and "${say('mueDecay')}."</p>`,
      `<p>For the FineWeb ablation: ${big(FWD.D)} tokens over ${big(FWD.edu)} is ${f2(s.epochsEdu)} passes of FineWeb-Edu, and ${f2(s.epochsRaw)} passes of FineWeb (our arithmetic). No token repeats, so the small pool cost nothing in repeats.</p>`,
      `<p>The limit gives a rule of thumb (our reading, and the paper's limit comes from its own models and data, so treat ${MUED.cap} as a hint): ${raw(FORMULA.mult)}, and ${raw(FORMULA.minKeep)}. For FineWeb that is ${pct(s.minKeepRaw)} of the pool, far below the ${pct(s.keepEdu)} that was kept.</p>`,
    ],
    callout: { kind: 'insight', text: 'The more tokens you plan to train, the less you can afford to throw away.' },
    changes: [['~', 'budget multiple sets the smallest safe keep']],
    metrics: chips('a repeat limit', `${MUED.cap} passes`, `keep at least ${pct(s.minKeepRaw)}`),
    scene: () => tableCard('Passes over the pool (our arithmetic)', [['pool', 14, 'start'], ['tokens', 250, 'end'], ['passes', 406, 'end']], [
      ['FineWeb', big(FWD.raw), f2(s.epochsRaw)],
      ['FineWeb-Edu', big(FWD.edu), f2(s.epochsEdu)],
    ], 'few repeats', 1),
  },
  {
    short: 'A seeded filter', chapter: 'concept', title: 'A filter you can run',
    body: [
      `<p>Our simulation (not a measurement): ${fmtInt(DEMO.docs)} documents, each with a hidden quality between zero and one. A scorer sees the quality plus noise: ${raw(CMD.score)}, with noise up to ${DEMO.noise}. We keep the top share by score and train for ${DEMO.budgetMult} times the raw pool, so keeping less means more passes. Random numbers: ${raw(CMD.seed)}.</p>`,
      `<p>The mean quality of the whole pool is ${f3(s.base)}. Keeping the top half lifts it to ${f3(rows[1].meanQ)}; keeping the top ${keep(rows[4].f)} lifts it to ${f3(rows[4].meanQ)}, still short of the ${f3(rows[4].oracle)} a perfect scorer would give. Noise in the scorer costs quality. "Truly good" in the table means a hidden quality of at least ${DEMO.good}: the share of kept documents that pass.</p>`,
      `<p>The price shows in the last column. With ${raw(FORMULA.minKeep)} = ${DEMO.budgetMult} ÷ ${MUED.cap} = ${pct(s.minKeep)}, the keep share of ${keep(rows[2].f)} already means ${f1(rows[2].epochs)} passes, past the ${MUED.cap}-pass limit. Run the Python cell below and change the budget or the noise.</p>`,
    ],
    callout: { kind: 'warn', text: 'A better pool and more repeats pull in opposite directions. This is only a toy: it shows the shape, not a loss.' },
    changes: [['+', 'quality of what is kept rises'], ['-', 'passes over it rise too']],
    metrics: chips('our simulation', `${fmtInt(DEMO.docs)} documents`, `${f3(rows[1].meanQ)} at half`),
    scene: () => tableCard('Keep share, quality, passes (our simulation)', [['keep', 14, 'start'], ['quality', 160, 'end'], ['truly good', 290, 'end'], ['passes', 406, 'end']],
      rows.map(keepRow), 'quality against repeats', 2),
  },
  {
    short: 'phi-1', chapter: 'concept', title: 'phi-1: a small clean pool taken far',
    body: [
      `<p>Gunasekar et al. trained a small code model: "${say('phiAbs')}". Its pool came from a classifier trained on labels from a large model ("${say('phiFilter')}") plus text written by a large model. Their comparison holds the model size fixed (The Stack+ is the plain code data the other model trained on): "${say('phiCmp')}" Our division: the clean run used ${f2(s.tokRatio)} of the tokens and ${f2(s.hourRatio)} of the GPU hours of the plain-data run. The paper shows the plain-data score in a bar chart; we did not read it off.</p>`,
      `<p>The paper says its base model "${say('phiBase')}". It also repeated its pool heavily: "${say('phiEpochs')}", with ${PHID.epochs} passes, ${f1(s.phiOver)} times the ${MUED.cap}-pass limit above. We did not find a test of what those repeats cost it in the text we saved.</p>`,
      `<p>Three limits on the story. The paper says "${say('phiNarrow')}": writing short Python functions from their descriptions, scored on coding benchmarks. The paper's comparison table lists dataset sizes, not training tokens, so we do not compute a compute ratio against larger models (our division of dataset sizes is ${f1(s.poolRatio)} times, the paper says "${say('phiSmall')}"). And the cost of the large model that wrote and labelled the data is not counted.</p>`,
    ],
    callout: { kind: 'warn', text: 'Strong evidence that clean data can help a lot, weak evidence for equal-compute claims.' },
    changes: [['+', 'fewer tokens and GPU hours, same model size'], ['~', 'narrow test, repeated pool']],
    metrics: chips('code model', `${f2(s.hourRatio)} of GPU hours`, `${PHID.epochs} passes`),
    scene: () => barsCard('Clean run against plain run (ours)', [
      { label: 'tokens', v: s.tokRatio, text: f2(s.tokRatio), color: COL.hit },
      { label: 'GPU hours', v: s.hourRatio, text: f2(s.hourRatio), color: COL.hit },
      { label: 'plain run', v: s.plain, text: f2(s.plain), color: COL.changed },
    ], 'less for the same size'),
  },
  {
    short: 'Which to keep', chapter: 'concept', title: 'Which examples to keep',
    body: [
      `<p>Sorscher et al. ask which training examples to keep when you can only keep some. Their theory predicts: "${say('sorHard')}" The reason in one line: with little data you need the typical cases first; with plenty, the typical ones are already covered and the hard ones teach more (our reading).</p>`,
      `<p>Their motivation for caring, citing another paper's language-model scaling curve rather than a run of their own (loss in nats is the model's average surprise per token; lower is better): "${say('sorPower')}" Pruning well might beat that. They report that "${say('sorWhere')}".</p>`,
      `<p>Two limits. These are image classifiers, not language models, so the rule is a hint for text, not a result. And choosing what is hard needs a scorer. In their test of ten pruning metrics on ImageNet, the authors found that "${say('sorMetric')}". Our reading: for web text, a cheap classifier like FineWeb-Edu's is the practical version, and you test it on your own model.</p>`,
    ],
    callout: { kind: 'tip', text: 'How much data you start with changes which examples are worth keeping.' },
    changes: [['~', 'scarce data: keep easy; plentiful data: keep hard']],
    metrics: chips('image classifiers', 'a good scorer', 'a hint for text'),
    scene: () => textCard('What to keep, by pool size', [
      'plenty of data: keep the hard examples',
      'scarce data: keep the easy ones',
      'shown for images, not for text',
      'test it on your own model',
    ], 'it depends'),
  },
  {
    short: 'Take away', chapter: 'result', title: 'When cleaner beats more',
    body: [
      `<p>What the evidence shows: at the same model size and tokens trained, a filtered pool scored higher on knowledge tests (FineWeb-Edu: MMLU ${FWD.mmluFrom}% to ${FWD.mmluTo}%). Near copies were ${LEED.c4}% to ${LEED.news}% of the examples in the web datasets Lee et al. studied; removing them reduced memorising.</p>`,
      `<p>What limits it: the filter costs GPU time; a strict filter can hurt other tests; and a small pool forces repeats, which stop paying after a few passes. For your own run, compute the budget multiple and the smallest safe keep share before you pick a threshold (${raw(FORMULA.minKeep)}).</p>`,
      `<p>What we could not show: a clean-versus-more comparison at equal compute for code or for your domain. Nothing here was run on a GPU. Next: lesson 7.13, sizing a model you will serve.</p>`,
    ],
    callout: { kind: 'tip', text: 'Clean beats more only while the clean pool is big enough to avoid heavy repeats.' },
    changes: [['+', 'compare at equal tokens trained'], ['+', 'price the filter and the repeats']],
    metrics: chips('all', 'filter plus repeats', 'a cleaner pool'),
    scene: () => textCard('Cleaner or more: the checks', [
      'same model, same tokens trained',
      'price the filter, once per pool',
      'compute the smallest safe keep',
      'test the benchmarks you did not tune on',
    ], 'four checks'),
  },
];

export const lesson = {
  id: 't7-quality-quantity', number: '7.12', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Quality vs quantity',
  summary: 'When a smaller, cleaner pool of text beats a bigger raw one at the same compute: what the FineWeb comparison shows, what filtering costs, and where a small pool starts to repeat.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.13 Sizing a model you will serve', nextHref: '#/7.13/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a same-compute test is, and what the clean pool gave', step: 3 },
    { text: 'What filtering costs and what it drops', step: 5 },
    { text: 'Where a small pool starts to repeat', step: 8 },
    { text: 'How far phi-1 and the pruning theory carry', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-quality-quantity.py', import.meta.url), 'The FineWeb numbers, then a seeded pool: keep the top share by a noisy score and watch the passes rise. Change the noise or the budget and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-quality-quantity/math.js'),
  },
};
