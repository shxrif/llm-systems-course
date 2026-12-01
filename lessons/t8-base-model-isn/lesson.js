// Lesson 8.1: Why a base model isn't an assistant. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-base-model-isn.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, KINDS, NAME, PRE, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, pct, big,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it applies'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const [d0, d1, d2] = s.doses;
const rowQ = PRE.Q.map((c) => c / PRE.Q.reduce((a, b) => a + b, 0));

const steps = [
  {
    short: 'Question in', chapter: 'problem', title: 'Ask a base model a plain question',
    body: [
      `<p>A <b>base model</b> is what pretraining produces: a network trained to predict the next <b>token</b> (a piece of text, such as a word or part of one) of a huge pile of text. Nobody asked it to answer anyone. The InstructGPT paper puts it like this: "${say('unintended')}."</p>`,
      `<p>Type a question and nothing else, and the model sees the start of a document. It may answer. It may also add more questions, or drift to another topic. We will not show a real transcript here, because we ran no model. We build a small toy that shows the same effect, and then add what each training stage changes.</p>`,
      `<p>The paper's name for the mismatch: "${say('misaligned')}." It adds: "${say('notAligned')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A base model continues text. Answering is only one of the ways text can continue.' },
    changes: [['+', 'a base model predicts the next token'], ['-', 'nobody trained it to answer']],
    metrics: chips('after pretraining only', 'no extra data yet', 'a text continuer'),
    scene: () => textCard('A base model, asked a question', [
      'it was trained to continue text',
      'a question is the start of a document',
      'the next line may be another question',
      'answering was never the goal',
    ], 'continues, not answers'),
  },
  {
    short: 'The objective', chapter: 'concept', title: 'What pretraining rewards',
    body: [
      `<p>The training score for each token is ${raw(FORMULA.loss)}: the model is penalised when it gave the real next token a low probability. The paper describes the data as: "${say('objective')}."</p>`,
      `<p>Nothing in that score says "be helpful" or "stop when you are done". A model that predicts web text well must learn how questions look on the web, how forum threads run, how a quiz page lists question after question. Our reading: so it is good at continuing a question in whatever style the web would.</p>`,
      `<p>Our reading: the missing pieces are about <b>behaviour</b>, not knowledge: which continuation to prefer, and when to stop. Post-training is the set of stages that add them. This track covers the stages one at a time.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pretraining gives knowledge and fluency. Post-training changes which continuation the model prefers.' },
    changes: [['+', 'knowledge of how text looks'], ['-', 'no preference for answering']],
    metrics: chips('the pretraining loss', 'one token at a time', 'a next-token guesser'),
    scene: () => textCard('What the score checks', [
      'for each token, how likely was it?',
      'no step asks for a helpful reply',
      'no step asks the model to stop',
      'so answer or not is left to the data',
    ], 'no word about answering'),
  },
  {
    short: 'A toy', chapter: 'concept', title: 'A toy base model you can run',
    body: [
      `<p>Our toy has four kinds of line: a question (Q), an answer (A), other text (X) and the end of the document (E). It knows one thing, as counts: given the kind of the last line, how often each kind came next in its (invented) training pile. After a question, the counts are ${KINDS.map((k, i) => `${PRE.Q[i]} for ${NAME[k]}`).join(', ')}.</p>`,
      `<p>These counts are <b>made up by us</b>, not measured from any real corpus. Our reading behind them: web pages with lists of questions, exam pages and forum posts are common enough that a question is often followed by another question. The toy shows what such counts do; it does not show how much of the web looks like that.</p>`,
      `<p>The toy writes by drawing the next line kind by chance, in proportion to the counts, starting after our question. It stops at the end kind or after ${s.maxLines} lines. The random numbers come from a fixed formula (${raw(CMD.seed)}, then ${raw(CMD.pick)}), so JavaScript and the Python cell below print the same lines.</p>`,
    ],
    callout: { kind: 'warn', text: 'The counts are invented. The toy is about shape, not about real percentages.' },
    changes: [['+', 'a four-line-type toy'], ['~', 'counts invented by us']],
    metrics: chips('a made-up pile', `${s.maxLines} lines at most`, `${fmtInt(s.runs)} runs`),
    scene: () => tableCard('After a question, the next line is (our counts)', [['next line', 14, 'start'], ['share', 406, 'end']],
      KINDS.map((k, i) => [NAME[k], `${pct(rowQ[i])}`]), 'invented counts', 0),
  },
  {
    short: 'No SFT', chapter: 'concept', title: 'What the toy does with a question',
    body: [
      `<p>Run the toy ${fmtInt(s.runs)} times from one question. The first line written is an answer in ${pct(d0.answered)} percent of runs (the exact share from the counts is ${pct(d0.exactFirst)}). Only ${pct(d0.clean)} percent of runs give one answer and then stop. In ${pct(d0.runOn)} percent the toy runs on to the limit of ${s.maxLines} lines without ever ending.</p>`,
      `<p>That is the base-model look: it does produce answers sometimes, but not on purpose and not reliably, and it does not know when to stop. All three numbers are from our toy (our arithmetic and a seeded simulation), not a measurement of any real model.</p>`,
      `<p>A bigger base model would write more fluent continuations. It would not change what the training score rewards. On the paper's own pair of models, GPT-3 and InstructGPT: "${say('sameArch')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Scale makes the continuation better. It does not make answering the goal.' },
    changes: [['+', `answers first: ${pct(d0.answered)} percent`], ['-', `ends cleanly: ${pct(d0.clean)} percent`]],
    metrics: chips('the toy, no tuning', `${fmtInt(s.runs)} seeded runs`, `${pct(d0.answered)} percent answer`),
    scene: () => barsCard('Toy before any tuning', [
      { label: 'answers first', v: d0.answered, text: `${pct(d0.answered)}`, color: COL.hit },
      { label: 'answers, stops', v: d0.clean, text: `${pct(d0.clean)}`, color: COL.mixed },
      { label: 'never ends', v: d0.runOn, text: `${pct(d0.runOn)}`, color: COL.changed },
    ], 'rarely clean'),
  },
  {
    short: 'Stage one', chapter: 'concept', title: 'Stage one: show it what to do',
    body: [
      `<p><b>Supervised fine-tuning</b> (SFT) is the first stage: people write good replies to prompts, and the model trains on them with supervised learning. The paper: "${say('step1')}" Each such example is called a <b>demonstration</b>.</p>`,
      `<p>The size is small. The paper: "${say('sizes')}" Counting from its Table 6, the SFT training prompts are ${raw(EXPR.sft)} = ${fmtInt(s.sft)} (our arithmetic). Llama 2's authors stopped at ${fmtInt(s.llamaSft)} annotations and write: "${say('llamaQuality')}."</p>`,
      `<p>In our toy a demonstration is one question, one answer, then the end: it adds one count to the question-to-answer cell and one to the answer-to-end cell (${raw(FORMULA.toyOne)}). Real fine-tuning changes weights, not a table of counts, so the toy only copies the direction. Lesson 8.2 shows what the model sees in such an example; lesson 8.3 covers the training settings.</p>`,
    ],
    callout: { kind: 'insight', text: 'SFT adds examples of the behaviour, in the same format as pretraining.' },
    changes: [['+', 'demonstrations of answers'], ['+', 'a signal to stop']],
    metrics: chips('stage one', `${fmtInt(s.sft)} prompts (paper)`, 'answers on purpose'),
    scene: () => barsCard('SFT data: prompts or annotations', [
      { label: 'InstructGPT', v: s.sft, text: fmtInt(s.sft), color: COL.hit },
      { label: 'Llama 2', v: s.llamaSft, text: fmtInt(s.llamaSft), color: COL.mixed },
    ], 'tens of thousands'),
  },
  {
    short: 'A few examples', chapter: 'concept', title: 'More demonstrations, more answers',
    body: [
      `<p>Add demonstrations to the toy and run it again. With ${fmtInt(d1.n)} demonstrations the first line is an answer in ${pct(d1.answered)} percent of runs, and ${pct(d1.clean)} percent end cleanly after one answer. With ${fmtInt(d2.n)}: ${pct(d2.answered)} and ${pct(d2.clean)} percent. The never-ending runs fall from ${pct(d0.runOn)} to ${pct(d2.runOn)} percent.</p>`,
      `<p>The exact shares, from the counts, are ${pct(d1.exactFirst)} and ${pct(d2.exactFirst)} percent for answering first (our arithmetic); the simulation lands close to them.</p>`,
      `<p>Our reading: this is why a modest set of demonstrations can change behaviour so much. They do not teach new facts. They move the model's preference among continuations it already could write. Lesson 8.4 asks which examples to pick.</p>`,
    ],
    callout: { kind: 'warn', text: 'A better answering rate is not the same as a correct answer. The toy has no facts at all.' },
    changes: [['+', 'answers first rise with demonstrations'], ['+', 'runs end more often']],
    metrics: chips('the toy with SFT', `${fmtInt(d1.n)} to ${fmtInt(d2.n)} demos`, `${pct(d1.answered)} to ${pct(d2.answered)} percent`),
    scene: () => tableCard('Toy results by number of demonstrations', [['demos', 14, 'start'], ['answers', 190, 'end'], ['and stops', 300, 'end'], ['never ends', 406, 'end']],
      s.doses.map((d) => [fmtInt(d.n), pct(d.answered), pct(d.clean), pct(d.runOn)]), 'answers rise', 2),
  },
  {
    short: 'Stage two', chapter: 'concept', title: 'Stage two: teach it a score',
    body: [
      `<p>Demonstrations show one good reply. They do not say how much better one reply is than another. So the second stage collects <b>comparisons</b>: for one prompt, several replies, ranked by people. The paper: "${say('step2')}"</p>`,
      `<p>A <b>reward model</b> is a network that reads a prompt and a reply and outputs one number, the score. From the paper's Table 6, its training prompts come to ${raw(EXPR.rm)} = ${fmtInt(s.rm)} (our arithmetic). Lesson 8.9 builds the maths that turns "A beats B" into a score.</p>`,
      `<p>What stage two adds: a way to compare two answers that are both fine, such as a short clear one and a long hedging one. It does not change the language model yet. It builds the judge.</p>`,
    ],
    callout: { kind: 'tip', text: 'Stage two does not edit the model. It builds a judge for stage three.' },
    changes: [['+', 'a score for any reply'], ['~', 'the language model itself is unchanged']],
    metrics: chips('stage two', `${fmtInt(s.rm)} prompts (paper)`, 'a reward model'),
    scene: () => textCard('What the comparisons give', [
      'one prompt, several replies',
      'people rank the replies',
      'a network learns to predict the ranking',
      'its output is one score per reply',
    ], 'a judge, not a writer'),
  },
  {
    short: 'Stage three', chapter: 'concept', title: 'Stage three: climb the score, on a leash',
    body: [
      `<p>The third stage uses the score as a reward and trains the model to write replies that score higher. The paper: "${say('step3')}" The method is reinforcement learning (RL): try a reply, get a reward, make high-reward replies more likely. The paper uses an algorithm called PPO (lesson 8.13).</p>`,
      `<p>The prompts here need no human labels: the paper calls them "${say('ppoNoLabels')}", and the dataset has ${fmtInt(s.ppo)} training prompts (our count from Table 6). Humans are still needed for the written replies of stage one and the rankings of stage two.</p>`,
      `<p>One more piece keeps the model from wandering: "${say('kl')}." The KL penalty is a cost for moving too far from the stage-one model (lesson 8.14). Lesson 8.17 shows a way to skip the reward model altogether.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stage three needs prompts and a judge, not new written answers.' },
    changes: [['+', 'replies that score higher'], ['~', 'a penalty for drifting far']],
    metrics: chips('stage three', `${fmtInt(s.ppo)} prompts (paper)`, 'a tuned policy'),
    scene: () => textCard('Three stages, one idea each', [
      'SFT: show good replies',
      'reward model: learn a score',
      'RL: write what scores well',
      'leash: do not drift too far',
    ], 'show, score, climb'),
  },
  {
    short: 'Small beats big', chapter: 'concept', title: 'Does that beat a bigger model?',
    body: [
      `<p>The paper's headline: "${say('preferred')}" The size ratio is ${raw(FORMULA.ratio)} = ${f1(s.ratio)} times (our arithmetic).</p>`,
      `<p>At the larger size, from the same paper: the tuned model is preferred to GPT-3 outputs ${s.win} percent of the time, give or take ${s.winPm}, and to GPT-3 given a few worked examples in its prompt (few-shot) ${s.few} percent of the time, give or take ${s.fewPm}. On the TruthfulQA test, "${say('truthful')}."</p>`,
      `<p>Limits: the judges are the paper's labelers (the people hired to write and rank replies), on the paper's prompts, and the paper itself says: "${say('mistakes')}" We did not run any of this: these are the authors' measurements, on their setup.</p>`,
    ],
    callout: { kind: 'warn', text: 'A win in labeler preference is not a win at every task.' },
    changes: [['+', 'small tuned model preferred to big base'], ['-', 'still makes simple mistakes']],
    metrics: chips('the InstructGPT paper', `${f1(s.ratio)} times smaller`, `${s.win} percent preferred`),
    scene: () => barsCard('Parameters (paper, intro)', [
      { label: 'GPT-3', v: s.large, text: big(s.large), color: COL.changed },
      { label: 'InstructGPT', v: s.small, text: big(s.small), color: COL.hit },
    ], 'preferred anyway'),
  },
  {
    short: 'Take away', chapter: 'result', title: 'What to keep',
    body: [
      `<p>A base model is a good continuer of text that was never asked to answer. In our toy, ${pct(d0.answered)} percent of runs answered first and ${pct(d0.clean)} percent ended after one answer; ${fmtInt(d2.n)} demonstrations moved those to ${pct(d2.answered)} and ${pct(d2.clean)} percent. The toy's counts are invented, so only the direction counts.</p>`,
      `<p>Post-training adds three things, in order: demonstrations (stage one), a score learned from comparisons (stage two), and a policy tuned to that score on a leash (stage three). Llama 2's authors describe their chat model as: "${say('llamaChat')}."</p>`,
      `<p>Next: lesson 8.2 opens up stage one and asks what the model actually reads and which tokens it learns from.</p>`,
    ],
    callout: { kind: 'tip', text: 'Base model: knows how text goes. Assistant: also prefers helpful, honest, safe replies.' },
    changes: [['+', 'know the three stages and what each adds']],
    metrics: chips('all stages', 'tens of thousands', 'an assistant'),
    scene: () => textCard('Base model to assistant', [
      'pretraining: continue any text',
      'SFT: show answers and when to stop',
      'reward model: learn what people prefer',
      'RL: write what scores well, on a leash',
    ], 'three stages on top'),
  },
];

export const lesson = {
  id: 't8-base-model-isn', number: '8.1', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Why a base model isn\'t an assistant',
  summary: 'What pretraining produces when you ask it a plain question, what each post-training stage adds (demonstrations, a reward model, reinforcement learning), shown with a small seeded toy and the numbers the InstructGPT and Llama 2 papers print.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '8.2 Chat templates and loss masks', nextHref: '#/8.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why a base model continues instead of answering', step: 2 },
    { text: 'A toy that shows the effect and what SFT changes', step: 6 },
    { text: 'What the reward model and RL stages add', step: 8 },
    { text: 'What the paper claims about small tuned models, and its limits', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-base-model-isn.py', import.meta.url), 'The toy base model and the three dataset sums. Change the counts or the number of demonstrations and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-base-model-isn/math.js'),
  },
};
