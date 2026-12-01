// Lesson 8.4: SFT data. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-sft-data.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, LIMA, ALPAGASUS, LLAMA2, TOPICS, TOPIC_WEIGHT, THRESHOLDS, KEEP_TENTHS, LEN, TEMPS, POOL, BUDGET,
  DUP_PCT, MISGRADE_PCT, QUALITY_CUT, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, times, tenth,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (data, size, lever) => ({ data: metric(data, 'what we look at'), size: metric(size, 'how many'), lever: metric(lever, 'what we pull') });
const [, cDedup, cRules] = s.stages, [m1, m3] = s.mixes;
const cut = (th) => tenth(th);

const steps = [
  {
    short: 'The claim', chapter: 'problem', title: 'Can one thousand examples beat fifty-two thousand?',
    body: [
      `<p>SFT (supervised fine-tuning) shows a base model good answers and trains it to write them (lesson 8.1). The data is what the model learns from, so two questions matter: how many examples, and which ones.</p>`,
      `<p>The LIMA paper tested it. The authors fine-tuned LLaMA 65B on ${fmtInt(LIMA.total)} curated examples, with no reinforcement learning. In their study of ${fmtInt(LIMA.test)} test prompts, ${qt('more')}. Against GPT-4, LIMA's answers were equal or better in ${LIMA.vsGpt4}% of cases.</p>`,
      `<p>This lesson reads that result carefully, then cleans and mixes a made-up pool of examples to show the steps. The pool is ours and the numbers from it are our arithmetic; nothing here was trained or run on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading: in this paper\'s setup, which examples were picked mattered more than how many.' },
    changes: [['+', 'a small, chosen set']], metrics: chips('SFT examples', `${fmtInt(LIMA.total)} against ${fmtInt(LIMA.alpaca)}`, 'which ones'),
    scene: () => barsCard('Training examples', [
      { label: 'LIMA', v: LIMA.total, text: fmtInt(LIMA.total), color: COL.hit },
      { label: 'Alpaca set', v: LIMA.alpaca, text: fmtInt(LIMA.alpaca), color: COL.mixed },
    ], 'fewer examples, a better answer'),
  },
  {
    short: 'A format', chapter: 'concept', title: 'The idea: SFT teaches a format',
    body: [
      `<p>LIMA's authors state a hypothesis: ${qt('sah')} They call it the Superficial Alignment Hypothesis.</p>`,
      `<p>If that is right, the base model already has the knowledge, and SFT only has to show it how to answer. Then the set must be consistent in style and varied in topics. The paper's wording: ${qt('style')}. (Our reading: a reply that gets the format wrong costs more than a missing fact.)</p>`,
      `<p>Two limits. It is a hypothesis, tested on one base model and judged by people and by GPT-4. And our reading of it is narrow: it says little about skills the base model lacks (lesson 8.1 showed what pretraining gives). The paper's own ablations (step four) are the evidence, not the idea.</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask of each example: does it show the format I want, on a topic I need?' },
    changes: [['~', 'from "more data" to "right data"']], metrics: chips('what SFT adds', 'format and style', 'consistency'),
    scene: () => textCard('Two jobs', [
      'pretraining: knowledge and skills',
      'SFT: which format to answer in',
      'so: consistent style, varied prompts',
      'a hypothesis, tested on one model',
    ], 'SFT teaches how to answer'),
  },
  {
    short: 'The recipe', chapter: 'concept', title: 'Where the LIMA set came from',
    body: [
      `<p>The authors took ${fmtInt(LIMA.forum)} examples from community forums and wrote ${fmtInt(LIMA.authors)} themselves. Table one of the paper lists six sources. We show them with their counts; they add up to ${fmtInt(s.limaSum)}.</p>`,
      `<p>The table's note: ${qt('tokens')} The hand-written answers had one rule: ${qt('uniform')}. The authors say why they did not use a machine to write them: ${qt('authors')}</p>`,
      `<p>Our reading: at this size one person can read the whole set, and the ${fmtInt(LIMA.authors)} hand-written answers show how much work a uniform style takes. The paper also reports that perplexity (how well a model predicts held-out text) did not match answer quality: ${qt('perplexity')}. So the authors picked checkpoints by hand on a small held-out set, not by the loss curve.</p>`,
    ],
    callout: { kind: 'insight', text: 'A set this small can be read through by one person.' },
    changes: [['+', 'six sources, one style']], metrics: chips('LIMA training set', `${fmtInt(s.limaSum)} examples`, 'one style'),
    scene: () => tableCard('LIMA: examples per source', [['source', 14, 'start'], ['examples', 406, 'end']], LIMA.rows.map(([n, c]) => [n, String(c)]), `${fmtInt(s.limaSum)} in six sources`),
  },
  {
    short: 'Ablations', chapter: 'concept', title: 'What the ablations say about size, quality and variety',
    body: [
      `<p>An ablation changes one thing and holds the rest. LIMA's authors trained a 7B model (seven billion weights) on sets of ${fmtInt(LIMA.ablationSize)} examples and had ChatGPT grade the answers: ${qt('grader')}. They note that ${qt('sevenB')}.</p>`,
      `<p>Quality: ${qt('qualityGap')}. Variety: ${qt('diverse')} (Stack Exchange has many kinds of question; wikiHow has only how-to titles; the authors admit other differences may matter too.) Size: ${qt('plateau')} and ${qt('doubling')}.</p>`,
      `<p>Their summary: ${qt('scaling')}. Our reading: more of the same kind of example stops helping; a new kind or a better one still does. All this is on one 7B model with one grader, so treat the shape as evidence and the sizes as local.</p>`,
    ],
    callout: { kind: 'warn', text: 'Doubling the data did not help here. That is a result for this setup, not a promise for yours.' },
    changes: [['~', 'size matters less than quality and variety']], metrics: chips('7B ablations', `${fmtInt(LIMA.ablationSize)} examples each`, 'quality, variety'),
    scene: () => textCard('Three levers, one setup', [
      `quality: ${LIMA.gapPoints} points better filtered`,
      'variety: mixed prompts beat one kind',
      `size: up to ${LIMA.fold}-fold more, no gain`,
      'one 7B model, ChatGPT as the grader',
    ], 'quality and variety beat size'),
  },
  {
    short: 'Toy pool', chapter: 'concept', title: 'A made-up pool to clean',
    body: [
      `<p>To see the steps we need a pool. Ours has ${fmtInt(POOL)} examples in ${TOPICS.length} topics (${TOPICS.join(', ')}), made with seeded random numbers (Park-Miller, the same in the Python cell). Each example has a hidden quality: bad, ok or good. About ${QUALITY_CUT[0]} in a hundred are bad, ${QUALITY_CUT[1] - QUALITY_CUT[0]} ok and the rest good. Real data does not come with that label; here it lets us check our cleaning.</p>`,
      `<p>Four more made-up faults: about ${DUP_PCT} in a hundred examples are copies of an earlier one; some answers are too short or too long; some are in the first person (the paper filters those out); and a grader gives each example a score, but gives a random one in ${MISGRADE_PCT} of every hundred.</p>`,
      `<p>The pool starts with ${fmtInt(s.goodPool)} good examples out of ${fmtInt(POOL)}, which is ${pct(s.stages[0].share)}. The pool is in random order, so its first ${fmtInt(BUDGET)} work as a raw sample: ${fmtInt(s.raw.good)} are good, ${pct(s.raw.share)}. That is the baseline to beat. All numbers are our arithmetic on made-up data.</p>`,
    ],
    callout: { kind: 'tip', text: 'A toy with a known answer lets you test the cleaning. Real data never tells you which examples are good.' },
    changes: [['+', 'a pool with known quality']], metrics: chips('toy pool', `${fmtInt(POOL)} examples`, 'start: no cleaning'),
    scene: () => tableCard('Toy pool: share of each topic', [['topic', 14, 'start'], ['share', 406, 'end']], TOPICS.map((n, i) => [n, `${TOPIC_WEIGHT[i]}%`]), `${fmtInt(POOL)} examples, ${pct(s.stages[0].share)} good`),
  },
  {
    short: 'Copies', chapter: 'concept', title: 'Step one: remove copies',
    body: [
      `<p>Copies waste training steps and also hide how many different examples you have. A paper on pretraining data found the same: ${qt('dupData')}. It also reports: ${qt('tenTimes')}. And ${qt('valDup')}, so copies can leak test questions into training too. That paper is about pretraining text; our reading is that the same risk holds for an SFT pool, which is often gathered from overlapping sources (lesson 2.18 covers near-duplicates).</p>`,
      `<p>Our toy has exact copies only, so one line does it: ${raw(CMD.dedup)}. It keeps the first of each repeated key. ${fmtInt(s.copies)} of ${fmtInt(POOL)} examples go, leaving ${fmtInt(cDedup.n)}, and ${pct(cDedup.share)} of them are good, almost the same as before. Removing copies cuts size, not the share of good examples: a copy of a good example is still good.</p>`,
      `<p>Do this first, because a copy gets the same grader score as its original. Later counts then add up to something real.</p>`,
    ],
    callout: { kind: 'tip', text: 'Copies first. They change the count, not the quality.' },
    changes: [['-', `${fmtInt(s.copies)} copies`]], metrics: chips('toy pool', `${fmtInt(POOL)} to ${fmtInt(cDedup.n)}`, 'drop repeated keys'),
    scene: () => barsCard('Examples left', [
      { label: 'pool', v: POOL, text: fmtInt(POOL), color: COL.mixed },
      { label: 'after dedup', v: cDedup.n, text: fmtInt(cDedup.n), color: COL.hit },
    ], `${fmtInt(s.copies)} copies removed`),
  },
  {
    short: 'Rules', chapter: 'concept', title: 'Step two: simple rules',
    body: [
      `<p>Rules are cheap and exact. LIMA's Stack Exchange answers went through them. For each question they took the top answer, ${qt('seScore')}, and ${qt('seFilter')}. They also removed links and images. The aim was the style of a helpful assistant.</p>`,
      `<p>Our toy rules: keep answers between ${fmtInt(LEN.lo)} and ${fmtInt(LEN.hi)} characters and drop the first-person ones. They remove ${fmtInt(s.dropRules)} of ${fmtInt(cDedup.n)}, leaving ${fmtInt(cRules.n)}. The good share is ${pct(cRules.share)}, unchanged. Why? Our made-up lengths have nothing to do with quality, so the rules threw away good and bad alike.</p>`,
      `<p>Our reading: a rule helps only when it targets a fault you have seen in the data (step one of the checklist is reading a sample). A rule written without looking costs examples and buys nothing. Check what each rule removes.</p>`,
    ],
    callout: { kind: 'warn', text: 'Every rule discards examples. Print a sample of what it throws away.' },
    changes: [['-', `${fmtInt(s.dropRules)} by rules`]], metrics: chips('toy pool', `${fmtInt(cDedup.n)} to ${fmtInt(cRules.n)}`, 'length and style'),
    scene: () => tableCard('Toy pool: size and good share', [['stage', 14, 'start'], ['left', 250, 'end'], ['good', 406, 'end']], s.stages.map((x) => [x.label, fmtInt(x.n), pct(x.share)]), `rules cut size, not quality`, 2),
  },
  {
    short: 'Grader', chapter: 'concept', title: 'Step three: score and cut',
    body: [
      `<p>Rules cannot judge an answer. A grader can: a strong model, or a person, scores each example and you keep the high ones. AlpaGasus did this to the Alpaca set (a public set of instruction examples made with a larger model): it ${qt('filters')}. Its authors say the Alpaca data has low-quality examples, ones ${qt('lowQ')}. How they scored: ${qt('autoGrader')} At a score cut of ${ALPAGASUS.tau}, ${qt('cut')}.</p>`,
      `<p>A lower cut of ${ALPAGASUS.lowerTau} kept more: ${qt('lowerCut')}. That set matched the original Alpaca on some test sets and not on others. They also report ${ALPAGASUS.speedup}× faster training on a 7B model, from ${ALPAGASUS.minutesBefore} to ${ALPAGASUS.minutesAfter} minutes on ${ALPAGASUS.gpus} A100 GPUs: ${qt('faster')}. We take these as their reported results, not ours.</p>`,
      `<p>In our toy, the grader's scores overlap between ok and good and are random for ${MISGRADE_PCT} in a hundred examples. Precision is ${EXPR.precision}; recall is ${EXPR.recall}. The cut at ${cut(THRESHOLDS[0])} keeps ${pct(s.sweep[0].recall)} of the good ones but only ${pct(s.sweep[0].share)} of what it keeps is good. At ${cut(THRESHOLDS[2])} it is ${pct(s.sweep[2].share)} good but we lose ${pct(s.lostTop)} of the good ones. Our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'A high cut gives a cleaner set and a smaller one. You choose where to stand, and the grader can be wrong too.' },
    changes: [['-', `${fmtInt(s.dropped.score)} below the cut`]], metrics: chips('toy pool', `${fmtInt(cRules.n)} to ${fmtInt(s.keptN)}`, `cut at ${cut(KEEP_TENTHS)}`),
    scene: () => tableCard('Toy grader: three cuts', [['cut', 14, 'start'], ['kept', 150, 'end'], ['good share', 290, 'end'], ['good kept', 406, 'end']], s.sweep.map((x) => [cut(x.th), fmtInt(x.n), pct(x.share), pct(x.recall)]), 'a higher cut: cleaner, smaller', 2),
  },
  {
    short: 'Mix', chapter: 'concept', title: 'Step four: mix the topics',
    body: [
      `<p>After cleaning, the big topics still dominate: ${TOPICS.map((n, i) => `${s.counts[i]} ${n}`).join(', ')}. If you fill a fixed budget of slots in proportion to these counts, a small topic gets almost nothing. LIMA's authors sampled across Stack Exchange communities with a temperature, ${qt('uniformSample')}.</p>`,
      `<p>Our toy's rule (our own reading of a sampling temperature; the paper gives only its value): ${EXPR.weight}. A temperature of ${TEMPS[0]} keeps the pool's proportions. A temperature of ${TEMPS[1]} flattens them. Our toy fills a budget of ${fmtInt(BUDGET)}: with ${TEMPS[0]} the smallest topic, ${TOPICS[5]}, gets ${m1.alloc[5]}; with ${TEMPS[1]} it gets ${m3.alloc[5]}. Cooking drops from ${m1.alloc[0]} to ${m3.alloc[0]}.</p>`,
      `<p>Inside a topic we take the highest scores first. The share of good examples is about the same either way: ${pct(m1.share)} against ${pct(m3.share)}. What changes is who is covered. Cost: a small topic can run out of high scorers, so the flat mix reaches deeper into lower scores there.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count examples per topic after cleaning, not before. Cleaning is uneven.' },
    changes: [['~', `temperature ${TEMPS[0]} to ${TEMPS[1]}`]], metrics: chips('cleaned set', `${fmtInt(BUDGET)} slots`, `temperature ${TEMPS[1]}`),
    scene: () => tableCard('Slots per topic', [['topic', 14, 'start'], ['cleaned', 190, 'end'], [`T = ${TEMPS[0]}`, 300, 'end'], [`T = ${TEMPS[1]}`, 406, 'end']], TOPICS.map((n, i) => [n, String(s.counts[i]), String(m1.alloc[i]), String(m3.alloc[i])]), 'a flat mix keeps small topics', 5),
  },
  {
    short: 'Result', chapter: 'result', title: 'The set, and what to check',
    body: [
      `<p>In the toy, the first ${fmtInt(BUDGET)} examples of the raw pool are ${pct(s.raw.share)} good. After copies, rules, a grader cut at ${cut(KEEP_TENTHS)} and a temperature mix, our ${fmtInt(BUDGET)} are ${pct(m1.share)} good (temperature ${TEMPS[0]}) or ${pct(m3.share)} (temperature ${TEMPS[1]}). That is a statement about the data we made up. It is not a model result: we trained nothing.</p>`,
      `<p>Our reading: real projects match this shape. Llama 2's authors say of third-party SFT data: ${qt('insufficient')}. Of their own vendor-made data: ${qt('tens')}, and ${qt('stopped')} They also warn that ${qt('vendors')}, so check every batch you buy. The number to take away is not a size; it is that cleaning is a series of cuts you can count.</p>`,
      `<p>What we could not show: any trained model, any real dataset or any run on a GPU. The paper numbers are quoted from the saved papers. Next: how a bigger model's outputs become training data, and what goes wrong with that (lesson 8.5). Forgetting after SFT comes in lesson 8.6.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read a sample, remove copies, apply rules you can justify, grade, then balance. Count what each step drops.' },
    changes: [['+', 'a counted pipeline']], metrics: chips('toy result', `${pct(m1.share)} good`, 'four counted cuts'),
    scene: () => barsCard(`Good share of ${fmtInt(BUDGET)} examples`, [
      { label: 'raw first', v: s.raw.share, text: pct(s.raw.share), color: COL.changed },
      { label: `T = ${TEMPS[0]}`, v: m1.share, text: pct(m1.share), color: COL.hit },
      { label: `T = ${TEMPS[1]}`, v: m3.share, text: pct(m3.share), color: COL.hit },
    ], 'cleaning raised the good share'),
  },
];

export const lesson = {
  id: 't8-sft-data', number: '8.4', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'SFT data',
  summary: 'Why a small, clean, varied set of examples can match a far bigger one, shown with LIMA, AlpaGasus and Llama 2, and a made-up pool cleaned in four counted steps.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.5 Distillation and synthetic data', nextHref: '#/8.5/1',
  metrics: [{ key: 'data', label: 'Data' }, { key: 'size', label: 'Size' }, { key: 'lever', label: 'Lever' }],
  legend: [],
  goals: [
    { text: 'What LIMA claimed and its limits', step: 2 },
    { text: 'Quality, variety and size', step: 4 },
    { text: 'Copies, rules and a grader', step: 8 },
    { text: 'Mixing topics with a temperature', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-sft-data.py', import.meta.url), 'Builds a made-up pool of examples, removes copies, applies rules and a grader cut, then fills a budget by topic with two temperatures. Change a cut or the budget and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-sft-data/math.js'),
  },
};
