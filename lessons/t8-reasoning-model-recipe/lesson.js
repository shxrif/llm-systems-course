// Lesson 8.20b: The full reasoning-model recipe. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-reasoning-model-recipe.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, BASES,
  SOURCES, CHECKED, WORK, DEEPER, f1, f2, pct, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const code = (x) => `<code>${esc(x)}</code>`;
const chips = (term, number, watch) => ({ term: metric(term, 'the idea'), number: metric(number, 'the number'), watch: metric(watch, 'what to watch') });
const [n1, n2, n3] = s.rs;
const [t4aime, t4gpqa, t4math] = s.t4;
const nm = (i) => s.dist[i].label;
const base32 = s.dist.find((d) => d.fam === 'Qwen' && d.size === s.t6.size).label;

const steps = [
  {
    short: 'Stages', chapter: 'problem', title: 'From a base model to a reasoning model',
    body: [
      `<p>A <b>base model</b> only continues text (lesson 8.1). A <b>reasoning model</b> first writes a long <b>chain of thought</b> (CoT, the steps it works through before it answers) and then gives the answer. How do you get from the first to the second?</p>`,
      `<p>This lesson follows the one recipe that a public paper writes down in full: DeepSeek-R1, in version v1 of its paper. Every published number below is from that paper, measured by its authors; every "our arithmetic" is ours. The paper says its recipe has ${qt('fourStages')}, and then names them: ${qt('twoTwo')}.</p>`,
      `<p>In order: a short supervised start, reinforcement learning on tasks with checkable answers, a large supervised round on filtered samples, then reinforcement learning on prompts of every kind. Before it comes an experiment with no supervised stage at all (R1-Zero), and after it comes a copy of the skill into small models (distillation, lesson 8.5). We cover this one recipe, not every lab's.</p>`,
    ],
    callout: { kind: 'insight', text: 'Two supervised stages and two reinforcement learning stages, in turn, then a copy into small models.' },
    changes: [['+', 'R1-Zero: no supervised stage'], ['+', 'R1: four stages'], ['+', 'small models by distillation']], metrics: chips('pipeline', `${s.stages} stages`, 'one paper only'),
    scene: () => textCard('The R1 recipe, in order', [
      'before: R1-Zero, RL on the base model',
      'first: supervised cold start',
      'second: RL on checkable tasks',
      'third: filtered samples, supervised again',
      'fourth: RL on prompts of every kind',
      'after: distill into small models',
    ], 'four stages'),
  },
  {
    short: 'R1-Zero', chapter: 'concept', title: 'R1-Zero: reinforcement learning on the base model',
    body: [
      `<p>The first experiment skips supervised data on purpose. The paper: ${qt('zeroGoal')}. The starting point and the method: ${qt('zeroBase')}. GRPO is the group-based method of lesson 8.19.</p>`,
      `<p>The reward is two rules and no reward model: ${qt('ruleBased')}. One is an <b>accuracy reward</b> (a maths answer is compared with the truth, code is run on test cases). The other is a <b>format reward</b> that asks for the thinking inside tags. Why no trained judge: ${qt('noNeural')} (hacking is lesson 8.20). The prompt template is a single line of structure, ${code(CMD.think)}, and the paper says it kept it bare: ${qt('template')}.</p>`,
      `<p>The paper's result: AIME 2024 (a hard maths exam), average pass@1 (the share of questions answered right on the first try, averaged over several sampled answers), rose from ${f1(s.zero.before)} to ${f1(s.zero.after)} during training. Our arithmetic: ${EXPR.gain}. With a majority vote over ${s.zero.votes} samples per question it reached ${f1(s.zero.cons)}. In the paper's comparison table the o1-0912 model scores ${f1(s.zero.o1)} and o1-mini ${f1(s.zero.mini)} on the same pass@1 measure, so R1-Zero sits between them.</p>`,
    ],
    callout: { kind: 'insight', text: 'Rules as the reward and a bare template were enough to lift a base model on a hard maths test.' },
    changes: [['+', 'accuracy rule and format rule'], ['-', 'any supervised data'], ['-', 'a trained reward model']], metrics: chips('R1-Zero', `${f1(s.zero.before)} to ${f1(s.zero.after)}`, 'AIME 2024 pass@1'),
    scene: () => barsCard('AIME 2024, pass@1 (the paper)', [
      { label: 'start of RL', v: s.zero.before, text: f1(s.zero.before), color: COL.mixed },
      { label: 'R1-Zero', v: s.zero.after, text: f1(s.zero.after), color: COL.own },
      { label: 'o1-mini', v: s.zero.mini, text: f1(s.zero.mini), color: COL.hit },
      { label: 'o1-0912', v: s.zero.o1, text: f1(s.zero.o1), color: COL.hit },
    ], 'R1-Zero'),
  },
  {
    short: 'Zero lacks', chapter: 'concept', title: 'What R1-Zero showed, and what it lacked',
    body: [
      `<p>Two things grew by themselves. The answers got longer: ${qt('longer')} And in one intermediate model the paper shows a moment where the model stops and tries again: it ${qt('aha')}. The paper calls it an "aha moment".</p>`,
      `<p>Our reading: the paper shows this once, from one model, and gives no count of how often it happens. Treat it as an example, not a measured rate.</p>`,
      `<p>The paper also lists what was wrong: ${qt('drawback')} A model that scores well but writes text people cannot read, or switches language halfway, is not a product. That is the reason the full recipe adds stages in front of the reinforcement learning.</p>`,
    ],
    callout: { kind: 'warn', text: 'High scores on checkable tasks do not make the text readable. The rule rewards the answer, not the writing.' },
    changes: [['+', 'longer thinking, by itself'], ['-', 'readable text'], ['-', 'one language per answer']], metrics: chips('R1-Zero drawbacks', 'readability', 'language mixing'),
    scene: () => textCard('R1-Zero, from the paper', [
      'gained: longer thinking as RL went on',
      'gained: a rethink step (one example)',
      'gained: high scores on checkable tasks',
      'lacked: readable writing',
      'lacked: one language per answer',
    ], 'scores, not readability'),
  },
  {
    short: 'Cold start', chapter: 'concept', title: 'Stage one: a supervised cold start',
    body: [
      `<p><b>Supervised fine-tuning</b> (SFT) trains the model on written examples (lesson 8.3). R1 starts with a small round of it: ${qt('coldFew')}. The reason the paper gives: ${qt('coldWhy')}.</p>`,
      `<p>The paper lists four ways it collected such data: few-shot prompting with a long CoT as the example; prompting models for detailed answers with reflection and checking; keeping R1-Zero outputs that were readable; and cleaning the results by hand. It gives no exact count, only "thousands".</p>`,
      `<p>The goal was readability: ${qt('readable')}. Our reading: this stage is not there to add skill. It sets the style that the next reinforcement learning stage will then push further.</p>`,
    ],
    callout: { kind: 'tip', text: 'A small set of long, readable examples sets the style before reinforcement learning starts.' },
    changes: [['+', 'thousands of long CoT examples'], ['+', 'a summary after the reasoning']], metrics: chips('cold start', 'thousands', 'no exact count given'),
    scene: () => textCard('Stage one: cold start data', [
      'size: thousands of samples, no exact count',
      'content: long chains of thought',
      'shape: reasoning, then a short summary',
      'filtered: not reader-friendly replies out',
      'used for: the model RL starts from',
    ], 'a small supervised start'),
  },
  {
    short: 'Reasoning RL', chapter: 'concept', title: 'Stage two: reinforcement learning, plus a language reward',
    body: [
      `<p>The second stage repeats R1-Zero's reinforcement learning, now from the cold-start model, on tasks with clear solutions: coding, maths, science, logic. A new problem showed up: CoT often mixed languages when prompts did. The paper's fix: ${qt('langReward')}. It adds the two rewards: ${qt('langSum')}. And it admits a cost: ${qt('langCost')}, kept because, in the paper's words, the reward aligns with human preferences and makes the text more readable.</p>`,
      `<p>Our demo, with a scale we chose (the paper gives none): accuracy is one for right and zero for wrong, and the language reward is the share of target-language words in the reasoning (${FORMULA.lang}). Four made-up traces of ten words each:</p>`,
      `<p>Our arithmetic: a right answer written with a lot of mixing, ${f2(s.worstRight)}, still beats a wrong answer in clean text, ${f2(s.bestWrong)}. With a direct sum on this scale the language term can at most tie them (a right answer with no target-language word at all would get ${f2(s.bestWrong)}). So the language reward breaks ties between right answers; it does not turn a wrong answer into a win.</p>`,
    ],
    callout: { kind: 'insight', text: 'A second reward fixes readability: summed with the accuracy reward, it only orders right answers.' },
    changes: [['+', 'language consistency reward'], ['~', 'a small score cost, accepted for readability']], metrics: chips('reward sum', `${f2(s.worstRight)} over ${f2(s.bestWrong)}`, 'our toy scale'),
    scene: () => tableCard('Our toy: accuracy + language', [['trace', 14, 'start'], ['language', 280, 'end'], ['total', 406, 'end']],
      s.traces.map((t) => [t.name, f2(t.lang), f2(t.total)]), 'language reward'),
  },
  {
    short: 'Filter + SFT', chapter: 'concept', title: 'Stage three: keep the correct samples, train again',
    body: [
      `<p>When the second stage has converged, its checkpoint writes the data for the next round. This is <b>rejection sampling</b>: draw several answers for each prompt and keep only the ones that pass. The paper: ${qt('reject')} It also widens the prompts. Some answers have no simple rule, so a model judges them: ${qt('judge')}. Replies with mixed languages, long paragraphs or code blocks in the reasoning were filtered out.</p>`,
      `<p>The sizes (the paper's): about ${fmtInt(s.data.reasoning)} reasoning samples, plus about ${fmtInt(s.data.general)} samples on writing, factual questions, self-description and translation, taken from the DeepSeek-V3 supervised data (for some of them DeepSeek-V3 wrote a CoT first; simple questions like "hello" got none). Our arithmetic: ${EXPR.data}, and ${pct(s.data.reasoningShare)} of it is reasoning.</p>`,
      `<p>One detail that is easy to miss: the training does not continue from the reinforcement learning checkpoint. The paper's introduction says the new data is used to retrain the base model: ${qt('retrain')}. The paper fine-tunes for ${s.data.epochs} epochs. Our reading: the RL checkpoint is a data factory here, and the new model starts again from the base.</p>`,
    ],
    callout: { kind: 'tip', text: 'The reinforcement learning checkpoint writes the data; the supervised round starts again from the base model.' },
    changes: [['+', 'filtered reasoning samples'], ['+', 'general samples'], ['~', 'training restarts from the base model']], metrics: chips('supervised round', `${fmtInt(s.data.total)} samples`, 'restart from base'),
    scene: () => tableCard('The supervised round (the paper)', [['part', 14, 'start'], ['samples', 406, 'end']], [
      ['reasoning, filtered', fmtInt(s.data.reasoning)],
      ['everything else', fmtInt(s.data.general)],
      ['total', fmtInt(s.data.total)],
    ], 'about this many', 2),
  },
  {
    short: 'What it keeps', chapter: 'concept', title: 'What rejection sampling keeps, in a toy',
    body: [
      `<p>The paper does not say how many samples it draws per prompt, so we built a toy to see what the filter does. Our setup: ${s.prompts} made-up prompts, ${s.perQ} at each pass rate from zero to one (the chance that one sample is correct). We draw N samples per prompt and keep the correct ones. The chance that a prompt gives at least one correct sample is ${FORMULA.cover}, where q is its pass rate.</p>`,
      `<p>Our arithmetic, with seeded random numbers beside it: at ${n1.n} sample per prompt, ${n1.cov.toFixed(1)} prompts give data; at ${n2.n}, ${n2.cov.toFixed(1)}; at ${n3.n}, ${n3.cov.toFixed(1)} (the simulation gave ${n3.simCovered}). More samples per prompt help less each time, because the ${s.never} prompts with a pass rate of zero never give anything, whatever N is.</p>`,
      `<p>Our reading of the toy: the kept set leans easy. The ${s.easyPrompts} easiest prompts, which pass at ${f2(s.easyFrom)} or more, give ${pct(s.easyShare)} of the kept samples. Prompts that the model solves rarely give a few samples, and unsolvable ones give none. So the size of the kept set says little about its mix. In the real recipe the mix depends on the prompts and on how many samples were drawn, which the paper does not report.</p>`,
    ],
    callout: { kind: 'warn', text: 'Rejection sampling keeps what the model can already do. Count the prompts that gave nothing.' },
    changes: [['+', `${s.never} prompts give nothing at any N`], ['~', 'the kept set leans toward easy prompts']], metrics: chips('our toy', `${s.never} give nothing`, `easy prompts ${pct(s.easyShare)}`),
    scene: () => tableCard('Our toy: prompts that give data', [['samples each', 14, 'start'], ['expected', 280, 'end'], ['simulated', 406, 'end']],
      s.rs.map((r) => [String(r.n), r.cov.toFixed(1), String(r.simCovered)]), 'never solved', 2),
  },
  {
    short: 'All prompts', chapter: 'concept', title: 'Stage four: reinforcement learning on every kind of prompt',
    body: [
      `<p>The last stage starts from the model of the supervised round: ${qt('afterSft')} The rewards differ by prompt type. For reasoning prompts the rule-based rewards of R1-Zero stay. For the rest: ${qt('general')}</p>`,
      `<p>Two rules about what the reward model sees: ${qt('helpful')}; ${qt('harmless')}. Our reading: judging only the summary for helpfulness keeps the reward away from the thinking text, so the thinking is not graded for style.</p>`,
      `<p>The paper's main comparison table compares the final model with DeepSeek-V3 and OpenAI-o1-1217. On AIME 2024, DeepSeek-R1 scores ${f1(t4aime.r1)} against ${f1(t4aime.v3)} for V3 and ${f1(t4aime.o1)} for o1-1217; on GPQA Diamond (hard science questions) ${f1(t4gpqa.r1)} against ${f1(t4gpqa.v3)} and ${f1(t4gpqa.o1)}; on MATH-500 ${f1(t4math.r1)} against ${f1(t4math.v3)} and ${f1(t4math.o1)}. Setup in the paper: pass@1 from several samples per question at temperature ${s.eval.temp} and top-p ${s.eval.topP}, with replies capped at ${fmtInt(s.eval.maxTokens)} tokens.</p>`,
    ],
    callout: { kind: 'insight', text: 'Rules grade the reasoning prompts; reward models grade the rest. The summary is judged for help, the whole reply for harm.' },
    changes: [['+', 'reward models for general prompts'], ['+', 'safety judged on the whole reply']], metrics: chips('final stage', `AIME ${f1(t4aime.r1)}`, 'authors’ own tests'),
    scene: () => tableCard('R1 against V3 (the paper)', [['test', 14, 'start'], ['V3', 280, 'end'], ['R1', 406, 'end']],
      s.t4.map((t) => [t.name, f1(t.v3), f1(t.r1)]), 'R1 against V3'),
  },
  {
    short: 'Distill', chapter: 'concept', title: 'Distillation: copy the skill into small models',
    body: [
      `<p>The finished R1 is the teacher. The paper fine-tunes smaller open models on the same ${fmtInt(s.data.total)} samples (lesson 8.5 covers distillation in general). The ${s.nBases} base models: ${BASES.map(code).join(', ')}. And it keeps the method plain: ${qt('noRl')}.</p>`,
      `<p>The paper's table of distilled models, AIME 2024 pass@1: ${s.dist.map((d) => `${d.label} ${f1(d.aime)}`).join(', ')}. For comparison the table gives GPT-4o-0513 ${f1(s.gpt4o.aime)}. The paper adds that RL on top of the distilled models helps further, and leaves it out: ${qt('rlLater')}.</p>`,
      `<p>Our reading: the Qwen rows rise with size, and the Llama rows follow the same direction, but the two families start from different base models, so we compare sizes inside a family only.</p>`,
    ],
    callout: { kind: 'insight', text: 'Distillation here is plain supervised training on the teacher’s filtered outputs. No reinforcement learning in these models.' },
    changes: [['+', 'six small models trained on the samples'], ['-', 'a reinforcement learning stage for them']], metrics: chips('distilled', `${s.nDist} models`, 'sizes inside a family'),
    scene: () => barsCard('Distilled models, AIME 2024', s.dist.map((d, i) => ({ label: d.label, v: d.aime, text: f1(d.aime), color: d.fam === 'Qwen' ? COL.own : COL.mixed })), 'distilled models'),
  },
  {
    short: 'Distill or RL', chapter: 'concept', title: 'Distill, or run reinforcement learning at your size?',
    body: [
      `<p>The paper asks it directly. It runs large-scale reinforcement learning on the ${base32} base model with maths, code and science data for more than ${fmtInt(s.t6.steps)} steps. That model, DeepSeek-R1-Zero-Qwen-32B, scores ${f1(s.t6.rl.aime)} on AIME 2024. The distilled model of the same size scores ${f1(s.t6.distill.aime)}. Our arithmetic: ${EXPR.gap}. A third model in the table, QwQ-32B-Preview, scores ${f1(s.t6.qwq.aime)}.</p>`,
      `<p>The paper's two conclusions: ${qt('vsRl')}. And: ${qt('beyond')}.</p>`,
      `<p>Our reading, with care: the table holds one run of each route. The teacher was itself made by reinforcement learning on a much larger base, so the table does not test whether reinforcement learning works on small models in general. The paper gives no compute figure for either run, so "enormous" is its word and we have no number to put beside it.</p>`,
    ],
    callout: { kind: 'tip', text: 'With a strong teacher available, try distillation first; the table suggests it can beat RL at the same size. It is one data point.' },
    changes: [['+', `a gap of ${f1(s.t6.gap)} points on AIME 2024`], ['~', 'one run of each route']], metrics: chips('same size', `gap ${f1(s.t6.gap)}`, 'one run each'),
    scene: () => barsCard('Same size, AIME 2024 (the paper)', [
      { label: 'RL only', v: s.t6.rl.aime, text: f1(s.t6.rl.aime), color: COL.mixed },
      { label: 'QwQ preview', v: s.t6.qwq.aime, text: f1(s.t6.qwq.aime), color: COL.hit },
      { label: 'distilled', v: s.t6.distill.aime, text: f1(s.t6.distill.aime), color: COL.own },
    ], 'two routes'),
  },
  {
    short: 'Did not work', chapter: 'concept', title: 'What the authors tried and dropped',
    body: [
      `<p>The paper has a section of attempts that did not work out. It says so itself: ${qt('notBroken')}. Two are named.</p>`,
      `<p><b>Process reward model</b> (PRM): a model that scores each step of the reasoning, not only the answer. The paper gives three limits. Defining a step: ${qt('prmDefine')}. Labels for each step are hard to get, by model or by hand. And ${qt('prmHack')}.</p>`,
      `<p><b>Monte Carlo tree search</b> (MCTS): search through partial answers, as game programs do. The paper's first problem: ${qt('mcts')}. The second is that the value model that guides the search is hard to train. Our reading: both ideas need a trained model to judge partial work, and the recipe that worked keeps to rules wherever a rule exists (lesson 8.22 covers search at answer time).</p>`,
    ],
    callout: { kind: 'insight', text: 'Step-level judges and tree search both needed a learned judge. The recipe that worked used rules where it could.' },
    changes: [['-', 'process reward model'], ['-', 'tree search during training']], metrics: chips('dropped', 'PRM and MCTS', 'not proven useless'),
    scene: () => textCard('Tried and dropped (the paper)', [
      'process reward: steps hard to define',
      'process reward: labels hard to get',
      'process reward: a judge gets hacked',
      'tree search: huge space of tokens',
      'tree search: value model hard to train',
    ], 'what did not work'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The recipe as a checklist',
    body: [
      `<p>Our reading, stage by stage, with what to check after each. First, read the base model's own answers; if they are readable, you may need less cold start. Second, a small readable supervised set, then reinforcement learning on tasks that a rule can grade, with a second reward for any habit you must stop (language here). Third, filtered samples, counted by prompt, with the share of prompts that gave nothing. Fourth, a last round for everything else, with rewards that match the prompt type. Last, distill for size and compare against RL at your size on your own held-out tests.</p>`,
      `<p>Keep the evaluation fixed. The paper says why: ${qt('greedy')}. And it warns about prompting the model: ${qt('fewShot')}, so it recommends asking in plain words.</p>`,
      `<p>What we could not verify: we read only version v1 of the paper, so later versions may differ; the paper gives no compute, cost or sample-count per prompt; every score is the authors' own; and no GPU run was made for this lesson. The two demos are toys. Next: the machinery that runs these loops at scale (lesson 8.21).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the base, start small and readable, grade by rule, filter and count, distill, keep one evaluation recipe.' },
    changes: [['+', 'a stage-by-stage checklist']], metrics: chips('recipe', `${s.stages} stages and a copy`, 'v1 of the paper'),
    scene: () => textCard('Your run, in order', [
      'read the base model’s own answers',
      'small readable supervised start',
      'RL on tasks a rule can grade',
      'filter samples, count empty prompts',
      'RL on prompts of every kind',
      'distill, compare with RL at your size',
    ], 'check, start, grade, filter'),
  },
];

export const lesson = {
  id: 't8-reasoning-model-recipe', number: '8.20b', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'The full reasoning-model recipe',
  summary: 'How a base model becomes a reasoning model, stage by stage, as the DeepSeek-R1 paper describes it: R1-Zero, cold start, reasoning reinforcement learning, rejection sampling, a final round, distillation. Two small seeded toys, and what the paper does not say.',
  minutes: 17, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.21 RL infrastructure', nextHref: '#/8.21/1',
  metrics: [{ key: 'term', label: 'Term' }, { key: 'number', label: 'Number' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'The four stages and what each one is for', step: 1 },
    { text: 'What pure reinforcement learning gave, and what it lacked', step: 3 },
    { text: 'What rejection sampling keeps and what it cannot', step: 7 },
    { text: 'Distillation against reinforcement learning at one size', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-reasoning-model-recipe.py', import.meta.url), 'Prints the paper’s numbers with our arithmetic, the language reward on four made-up traces, and rejection sampling over one hundred made-up prompts with seeded random numbers. Change the pass rates, the samples per prompt or the traces and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-reasoning-model-recipe/math.js'),
  },
};
