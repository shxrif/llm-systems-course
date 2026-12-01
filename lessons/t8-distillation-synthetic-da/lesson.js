// Lesson 8.5: distillation and synthetic data. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-distillation-synthetic-da.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, TOY, TOPK, TEACHER_WEIGHT_BYTES, ANSWER_TOKENS, ANSWERS, KL,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMB, fmtGB, times, pct, f2, f3, TRL_VERSION, R1D,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), gives: metric(result, 'what the student gets') });
const [t1, t2, t3] = s.t;
const [PARIS, LYON, , , BLUE] = TOY.tokens;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Copy a big model into a small one',
    body: [
      `<p>Qwen3-8B answers well, but its weights alone are ${fmtGB(TEACHER_WEIGHT_BYTES)} in BF16 (the total in its safetensors index). Qwen3-0.6B is far smaller and cheaper to serve. <b>Distillation</b> trains the small model, the <b>student</b>, to copy the big one, the <b>teacher</b>.</p>`,
      `<p>What can the student copy? Three things, and each is one step in this lesson: the teacher's <b>answers</b> (sequences), the teacher's whole row of <b>scores</b> at each position (logits, the raw numbers before the softmax of lesson 0.5), and the teacher's feedback on the student's <b>own tries</b> (on-policy).</p>`,
      `<p><b>Synthetic data</b> is the same idea seen from the data side: text a model wrote becomes the training set for another. The demos here are tiny and made up (six tokens, two peaks, a slip rate), and nothing was trained. They show the shape of each idea, not a result.</p>`,
    ],
    callout: { kind: 'insight', text: 'A student can copy answers, scores, or its own mistakes as the teacher corrects them.' },
    changes: [['+', 'three things to copy']], metrics: chips('training time', 'a teacher in the loop', 'a small model'),
    scene: () => textCard(`Teacher: Qwen3-8B. Student: Qwen3-0.6B`, [
      `copy its answers (sequences)`,
      `copy its scores (logits)`,
      `copy it on your own tries (on-policy)`,
      `text it wrote is "synthetic data"`,
    ], 'answers, scores, tries'),
  },
  {
    short: 'Soft labels', chapter: 'concept', title: 'A hard label hides what the teacher knows',
    body: [
      `<p>Take a made-up teacher row after "${esc(TOY.prompt)}". A hard label says "${PARIS}". The row says more: ${LYON} gets ${pct(t1.lyon, 2)}, ${BLUE} gets ${pct(t1.blue, 2)}. Both are tiny, yet ${LYON} is ${fmtInt(t1.lyonOverBlue)} times as likely as ${BLUE}. Hinton and colleagues: "${say('ratios')}"</p>`,
      `<p>Their picture: "${say('bmw')}" A student trained on the row learns which wrong answers are near misses. A student trained on the label never hears about it.</p>`,
      `<p>The paper calls these <b>soft targets</b>. In a language model the same row exists at every position of every answer: one score per vocabulary token.</p>`,
    ],
    callout: { kind: 'insight', text: 'The small probabilities say which mistakes are close to right.' },
    changes: [['+', 'train on the whole row']], metrics: chips('every position', 'a full row of scores', 'near misses'),
    scene: () => tableCard('A made-up teacher row (our toy)', [['token', 14, 'start'], [`T=${t1.T}`, 260, 'end'], [`T=${t3.T}`, 406, 'end']],
      TOY.tokens.map((tk, i) => [tk, pct(t1.p[i], 2), pct(t3.p[i], 2)]), 'a row, not a label', -1),
  },
  {
    short: 'Temperature', chapter: 'concept', title: 'Temperature softens the row',
    body: [
      `<p>A trained model is often so sure that the row looks like a label. A <b>temperature</b> T fixes that: divide every score by T before the softmax (${FORMULA.soft}). Hinton and colleagues: "${say('softer')}" Higher T pushes chance from the top token to the rest.</p>`,
      `<p>Our toy row: the top token holds ${pct(t1.paris, 1)} at T = ${t1.T}, ${pct(t2.paris, 1)} at T = ${t2.T} and ${pct(t3.paris, 1)} at T = ${t3.T}. At T = ${t3.T}, ${LYON} is only ${fmtInt(t3.lyonOverBlue)} times as likely as ${BLUE}, so the near misses show up in the loss.</p>`,
      `<p>Two facts from the paper: matching the raw scores is a special case ("${say('special')}"), and the soft-target gradients shrink as one over T squared, so when hard and soft targets are mixed the soft part is multiplied by T squared to keep the balance. In TRL ${TRL_VERSION} the loss function can divide by a temperature (${code('trlTemp')}), but the trainer's call to it passes none (${code('trlLossCall')}), and the ${raw(CMD.temp)} setting goes to the sampler (${code('trlSample')}). Our reading of the saved code: the divergence runs at temperature one and the setting only shapes the student's own answers.</p>`,
    ],
    callout: { kind: 'tip', text: 'Soften the row so the small probabilities are big enough to matter.' },
    changes: [['~', 'scores divided by T first']], metrics: chips('before the softmax', 'one division', `${pct(t3.off, 0)} off the top`),
    scene: () => barsCard('Chance not on the top token (our toy)', s.t.map((r) => ({ label: `T=${r.T}`, v: r.off, text: pct(r.off, 1), color: COL.hit })), 'higher T, softer row'),
  },
  {
    short: 'Cost of scores', chapter: 'concept', title: 'A row of scores is big',
    body: [
      `<p>For Qwen3-8B and Qwen3-0.6B the vocabulary is ${fmtInt(s.V)} tokens in both config files. One position's row in BF16 is ${EXPR.perPos} = ${fmtInt(s.per)} bytes. A default-length GKD answer of ${ANSWER_TOKENS} tokens is ${EXPR.perAnswer} = ${fmtMB(s.ans)}. ${fmtInt(ANSWERS)} answers would be ${fmtGB(s.all)} (our arithmetic, with our made-up set size).</p>`,
      `<p>Two ways out. One: keep only the top ${TOPK} scores per position, ${EXPR.topK} = ${fmtInt(s.topPer)} bytes, ${times(s.topRatio, 1)} smaller (our assumption: id and value stored side by side). Two: do not store anything; run the teacher on every batch. TRL's GKD trainer does the second: it puts the teacher in evaluation mode (${code('trlTeacherEval')}), runs it inside ${code('trlNoGrad')} (no gradients kept for the teacher), and the loss takes logits from both models, documented as ${code('trlShape')}. So both models and both full rows sit in memory at once.</p>`,
      `<p>TRL ${TRL_VERSION} also has a separate trainer, ${raw(CMD.distTrainer)}. A comment in the saved GKD code says that ${code('trlVllm')} ${code('trlFull')} (vLLM is the engine of Track 5).</p>`,
    ],
    callout: { kind: 'warn', text: 'Full teacher scores do not fit on disk for a real dataset: run the teacher live or keep a few per position.' },
    changes: [['+', 'teacher runs each batch']], metrics: chips('the loss', `${fmtMB(s.ans)} per answer`, 'full rows, no saving'),
    scene: () => tableCard('Teacher scores, BF16 (our arithmetic)', [['what', 14, 'start'], ['size', 406, 'end']], [
      ['one position', `${fmtInt(s.per)} bytes`], [`one answer`, fmtMB(s.ans)], [`${fmtInt(ANSWERS)} answers`, fmtGB(s.all)], [`top-${TOPK}, one position`, `${fmtInt(s.topPer)} bytes`],
    ], 'scores are big', 2),
  },
  {
    short: 'Answers only', chapter: 'concept', title: 'Copy the answers instead',
    body: [
      `<p>The cheaper recipe copies text. Kim and Rush call it sequence-level distillation: "${say('seqKd')}" The student then trains with the ordinary SFT loss (lesson 8.2), as if a person had written the answers. Their result, on machine translation (a student decoding greedily against a teacher using beam search, the slower search that keeps several candidate sentences): "${say('faster')}"</p>`,
      `<p>Why call it a weaker copy? A sample is one draw from the row. Our demo draws from the toy row at T = ${t1.T} with a seeded generator, ${s.repeats} times per size. One draw lands ${f3(s.study[0].tv)} away from the teacher (distance: half the sum of the gaps, zero is a perfect copy). ${fmtInt(s.study[3].n)} draws land ${f3(s.study[3].tv)} away, and still show only ${f2(s.study[3].seen)} of the ${fmtInt(TOY.tokens.length)} tokens on average, so the rare near misses stay hidden.</p>`,
      `<p>Answers are enough when you have many prompts and the student only needs the teacher's style. The scores teach more per example; the answers cost less per example. The next steps show where each one falls short.</p>`,
    ],
    callout: { kind: 'insight', text: 'One sample shows one token of the row; many samples are needed to show its shape.' },
    changes: [['+', 'student trains on teacher text']], metrics: chips('data build', 'teacher decoding only', 'the teacher\'s picks'),
    scene: () => barsCard('Distance from the teacher row (our toy)', s.study.map((r) => ({ label: `${fmtInt(r.n)} samples`, v: r.tv, text: f3(r.tv), color: COL.own })), 'samples are noisy'),
  },
  {
    short: 'Synthetic data', chapter: 'concept', title: 'Synthetic data: a model writes the training set',
    body: [
      `<p>Self-Instruct is the best-known recipe. Its authors: "${say('pipeline')}" A new instruction joins the pool only under a similarity rule: "${say('rouge')}" Run on GPT3, they report "${say('si52')}" and "${say('siGain')}".</p>`,
      `<p>Our reading: this is sequence-level distillation with the prompts written by the model too. The setup matters: the teacher and the student were the same model (GPT3), and the ${s.si.gain}% gain was on one benchmark, SuperNI, over the same model before tuning. It does not say that a small student can match a stronger teacher.</p>`,
      `<p>The warning. Shumailov and colleagues: "${say('collapse')}" The Self-Instruct authors name the same weakness: "${say('siTail')}" Rare cases are what a generated set loses first, so keep real data in the mix (more in lesson 8.4).</p>`,
    ],
    callout: { kind: 'warn', text: 'Generated text over-represents the common cases; rare cases fade first.' },
    changes: [['+', 'filter by similarity'], ['~', 'keep real examples in the mix']], metrics: chips('data pipeline', 'a teacher and a filter', 'many instructions'),
    scene: () => textCard('Self-Instruct, in order', [
      `a model writes new instructions`,
      `a model writes the answers`,
      `drop similar and invalid ones`,
      `fine-tune on what is left`,
    ], 'generate, filter, train'),
  },
  {
    short: 'Which gap', chapter: 'concept', title: 'Forward or reverse KL?',
    body: [
      `<p><b>KL divergence</b> measures how far one row is from another. It is not symmetric: ${FORMULA.fwd}; ${FORMULA.rev}. Which one you minimise decides who is blamed for a gap.</p>`,
      `<p>The GKD paper's figure notes say forward KL "is mode-covering": the student keeps some chance wherever the teacher has some. Reverse KL "is mode-seeking": it forces the student to be zero where the teacher is zero. Our toy: a teacher with two good answers (two peaks of ${pct(s.kl.teacherA, 1)} and ${pct(s.kl.teacherB, 1)}) and a student that can only make one smooth bump. Forward KL picks a wide bump that puts ${pct(s.kl.forward.gap, 1)} of its chance in the gap between the peaks, where the teacher has ${pct(s.kl.teacherGap, 1)}. Reverse KL picks a narrow bump on one peak: ${pct(s.kl.reverse.gap, 1)} in the gap, but ${pct(s.kl.reverse.b, 1)} on the other peak.</p>`,
      `<p>The paper's view of the trade: "${say('seekingTrade')}" and it adds: "${say('taskDep')}" The TRL config says: ${code('trlBeta')} The default sits in between (a generalised Jensen-Shannon mix), as in the paper.</p>`,
    ],
    callout: { kind: 'insight', text: 'A small student cannot hold every answer: forward KL spreads thin, reverse KL picks one.' },
    changes: [['+', 'choose the gap that is measured']], metrics: chips('the loss', 'one setting', 'cover or pick'),
    scene: () => tableCard('One-peak student, two-peak teacher (our toy)', [['fit', 14, 'start'], ['gap', 250, 'end'], ['peak A', 330, 'end'], ['peak B', 406, 'end']], [
      ['teacher', pct(s.kl.teacherGap, 1), pct(s.kl.teacherA, 1), pct(s.kl.teacherB, 1)],
      ['forward KL', pct(s.kl.forward.gap, 1), pct(s.kl.forward.a, 1), pct(s.kl.forward.b, 1)],
      ['reverse KL', pct(s.kl.reverse.gap, 1), pct(s.kl.reverse.a, 1), pct(s.kl.reverse.b, 1)],
    ], 'cover or choose', 2),
  },
  {
    short: 'On-policy', chapter: 'concept', title: 'Train where the student will walk',
    body: [
      `<p>A fixed set of teacher answers has a hole. The GKD authors: "${say('mismatch')}" Why: "${say('partial')}" Kim and Rush saw the same risk in translation: "${say('propagate')}"</p>`,
      `<p>Our arithmetic with a made-up slip chance of ${pct(s.eps, 0)} per token (${FORMULA.slip}): a ${s.slip[0].L}-token answer has at least one slip ${pct(s.slip[0].any, 1)} of the time, and a ${s.slip[1].L}-token answer ${pct(s.slip[1].any, 1)}. After the first slip the student reads text no teacher answer contained. The paper: "${say('cascade')}".</p>`,
      `<p>The fix is <b>on-policy</b> training: "${say('onPolicy')}" So the student writes, the teacher scores each token the student wrote, and the loss pulls the student's row toward the teacher's at those places. Writing costs decoding time on every step, the price of seeing real mistakes.</p>`,
    ],
    callout: { kind: 'insight', text: 'Teacher text shows where the teacher walks; on-policy data shows where the student actually goes.' },
    changes: [['+', 'student writes its own text'], ['+', 'teacher scores each token']], metrics: chips('data and loss', 'student decodes', 'fixes its own slips'),
    scene: () => barsCard(`Answers with a slip (made-up ${pct(s.eps, 0)} per token)`, s.slip.map((r) => ({ label: `${r.L} tokens`, v: r.any, text: pct(r.any, 1), color: COL.changed })), 'mistakes pile up'),
  },
  {
    short: 'TRL dials', chapter: 'concept', title: 'Three dials in the TRL trainer',
    body: [
      `<p>${raw(CMD.gkd)} in TRL ${TRL_VERSION} turns the ideas above into settings. ${raw(CMD.lmbda)}: ${code('trlLmbda')} It is a coin flip per batch (${code('trlRandom')}).</p>`,
      `<p>${raw(CMD.seqKd)}: ${code('trlSeqKd')} ${raw(CMD.beta)}: ${code('trlBeta')} Defaults in the saved config: ${raw(CMD.lmbda)} ${f2(s.defaults.lmbda)}, ${raw(CMD.beta)} ${f2(s.defaults.beta)}, ${raw(CMD.temp)} ${f2(s.defaults.temperature)}, ${raw(CMD.maxNew)} ${fmtInt(s.defaults.maxNew)}. The docs: "${say('trlAuthors')}"</p>`,
      `<p>Limits. The student and the teacher must share a vocabulary: the trainer raises an error otherwise, because GKD compares the teacher's full next-token distribution, ${code('trlVocab')} Its message points to ${code('trlGold')} The loss skips prompt and padding positions with the ignore value (${code('trlMask')}; lesson 8.2). On the paper's own tests (T5 students against a T5-XL teacher, on XSum, WMT and GSM8K), on-policy GKD gained ${times(s.gains.summarization, 1)} on summarization, ${times(s.gains.translation, 1)} on translation and ${times(s.gains.arithmetic, 1)} on arithmetic reasoning, measured against the improvement baseline distillation gave (relative gains, averaged over student sizes). That is the authors' number on their setup, not ours.</p>`,
    ],
    callout: { kind: 'tip', text: 'lmbda picks whose text, seq_kd picks teacher or data text, beta picks the gap.' },
    changes: [['+', 'lmbda, seq_kd, beta']], metrics: chips('trainer config', 'both models in memory', 'a student that copies'),
    scene: () => tableCard('GKD defaults, TRL (saved config)', [['setting', 14, 'start'], ['default', 406, 'end']], [
      [CMD.lmbda, f2(s.defaults.lmbda)], [CMD.beta, f2(s.defaults.beta)], [CMD.temp, f2(s.defaults.temperature)], [CMD.maxNew, fmtInt(s.defaults.maxNew)], [CMD.seqKd, 'False'],
    ], 'three dials', -1),
  },
  {
    short: 'Long traces', chapter: 'concept', title: 'Distilling long reasoning traces',
    body: [
      `<p>A reasoning model writes a long chain of thought before its answer (the whole recipe is lesson 8.20b). DeepSeek-R1 passed this skill to small models by the plain route of the earlier answers step. The paper: "${say('r1Epochs')}". The data is ${R1D.samples}K samples written by R1; for the reasoning part the appendix says: "${say('r1Rejection')}" The students are Qwen and Llama base models. The authors: "${say('r1NoRl')}"</p>`,
      `<p>Our reading: this is the answers-only recipe with much longer answers. The paper describes fine-tuning on the teacher's text, so the teacher's row of scores is not part of what it describes. Their own comparison, on a Qwen base against their reinforcement learning run of the same size: "${say('r1Vs')}" The same paper adds the limit: "${say('r1Beyond')}"</p>`,
      `<p>Length changes the cost. The paper's context cap for distillation is ${fmtInt(s.long.L)} tokens: "${say('r1Ctx')}". Our arithmetic, with the row size of Qwen3 (not the paper's students): the full scores for one trace that long take ${fmtGB(s.long.ans)}, which is ${fmtInt(s.long.ratio)} times the default GKD answer. A long trace is also more places for a student to slip.</p>`,
      `<p>TRL ${TRL_VERSION} has an on-policy trainer for this kind of job, ${raw(CMD.distTrainer)}. Its docs: "${say('trlDistOn')}" and "${say('trlDistWhy')}" That is the TRL authors' claim. The R1 paper did not use it, and we ran nothing, so on reasoning students it is an option to test, not a result.</p>`,
    ],
    callout: { kind: 'warn', text: 'R1 copied long answers by plain fine-tuning; on-policy is a TRL option we did not test.' },
    changes: [['+', 'long teacher traces as data'], ['+', 'on-policy trainer to try']], metrics: chips('data build', 'very long answers', 'a small reasoner'),
    scene: () => tableCard('Full scores for one answer (our arithmetic, Qwen3 row size)', [['answer', 14, 'start'], ['size', 406, 'end']], [
      [`${fmtInt(ANSWER_TOKENS)} tokens (GKD default)`, fmtMB(s.ans)], [`${fmtInt(s.long.L)} tokens (R1 context cap)`, fmtGB(s.long.ans)],
    ], 'long traces cost more', 1),
  },
  {
    short: 'Pick a recipe', chapter: 'result', title: 'Which recipe, in order of cost',
    body: [
      `<p>Cheapest first. First, teacher answers, filtered, then plain SFT: decoding only, no teacher in the training loop. Second, teacher scores on fixed text (${raw(CMD.supervised)}): a teacher forward pass per batch, full rows in memory. Third, student-written text with teacher scores (${raw(CMD.onPolicy)}): adds decoding by the student on every step.</p>`,
      `<p>What each buys: answers copy style; scores copy near misses; on-policy training repairs the student's own slips. What the demos could not show: how much any of this helps on real models. That needs a run and an eval, and none was made here. The paper's own average gains are above, and the paper says the best divergence depends on the task.</p>`,
      `<p>Next: why fine-tuning can damage old skills, and what on-policy data does about it (lesson 8.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Start with filtered teacher answers; add scores or on-policy data only if an eval says you need them.' },
    changes: [['+', 'answers, then scores, then own tries']], metrics: chips('your training run', 'grows with each step', 'measure each rung'),
    scene: () => textCard('Distillation recipes, cheapest first', [
      `teacher answers, then SFT`,
      `teacher scores on fixed text`,
      `student text, teacher scores`,
      `check each rung with an eval`,
    ], 'answers, scores, tries'),
  },
];

export const lesson = {
  id: 't8-distillation-synthetic-da', number: '8.5', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Distillation and synthetic data',
  summary: 'How a small model learns from a big one: copying its answers, its whole row of scores, or its feedback on the small model\'s own tries, and what the TRL trainer exposes.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.6 Forgetting old skills', nextHref: '#/8.6/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the whole row beats a label', step: 2 },
    { text: 'What copying answers can and cannot show', step: 5 },
    { text: 'Forward and reverse KL', step: 7 },
    { text: 'On-policy training and the TRL dials', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-distillation-synthetic-da.py', import.meta.url), 'Sizes of the teacher\'s scores, a temperature on a made-up row, how well samples copy it, a one-peak student against a two-peak teacher, and slips. Change the row, the sample counts or the slip chance and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-distillation-synthetic-da/math.js'),
  },
};
