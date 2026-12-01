// Lesson 7.13a: small models from big ones, by distillation and by pruning. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-distil-prune.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, SIX, INF, RATIO, GEMMA, MINI, QWEN, DEMO_A, DEMO_B,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, sci1, f1, f2, f3, times, pct, bn, tn,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), a = s.a, b = s.b, g = s.gemma, c = s.chin, fam = s.family, mi = s.mini, q = s.qwen;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (idea, cost, gives) => ({ idea: metric(idea, 'the idea'), cost: metric(cost, 'the cost'), gives: metric(gives, 'what you get') });
const last = a.rows[a.rows.length - 1];
const arch = MINI.arch;

const steps = [
  {
    short: 'Two routes', chapter: 'problem', title: 'A small model without the full bill',
    body: [
      `<p>Lesson 7.13 argued that a model many people will use should be small and trained on many tokens. Training a small model from scratch means paying for all those tokens. There is another start: take a big model that already exists and make a small one from it.</p>`,
      `<p>Two ways to do that. <b>Distillation</b>: the big model (the <b>teacher</b>) produces outputs, and the small model (the <b>student</b>) is trained to copy them. <b>Pruning</b>: cut parts out of the big model, then retrain what is left. What does each cost, and what does the small model keep?</p>`,
      `<p>The numbers below come from four papers, each with its own setup, which we name beside every figure. The two small demos are our own seeded toys. No GPU was run for this lesson. We mark our sums "our arithmetic" and our interpretations "our reading".</p>`,
    ],
    callout: { kind: 'insight', text: 'Distillation copies a big model\'s outputs. Pruning cuts a big model down and retrains it.' },
    changes: [['+', 'two ways to get a small model']], metrics: chips('copy or cut', 'a teacher first', 'a smaller model'),
    scene: () => textCard('Two ways down from a big model', ['distil: the student copies the teacher', 'prune: cut parts out, then retrain', 'both start from a model that exists'], 'two routes'),
  },
  {
    short: 'Soft targets', chapter: 'concept', title: 'Distillation: learn from the whole answer',
    body: [
      `<p>Normal training shows the model the one token that came next in the text: a "one-hot" target, which puts all the weight on that token and none on the rest. Distillation shows it more. Gemma 2's report says the method "${say('gemmaRich')}". The loss (the number training tries to shrink) is the cross-entropy, a score of how far one set of odds is from another, between the teacher's distribution and the student's: "${say('gemmaKD')}".</p>`,
      `<p>The idea is older (Hinton and colleagues). Their reason: "${say('hintonRel')}" They also soften the teacher's answer: "${say('hintonRaise')}". The rule: ${FORMULA.soft}, where the logits are the model's raw scores before they become odds, and <b>T</b> is the temperature. "${say('hintonSoft')}"</p>`,
      `<p>Our toy shows the effect (our arithmetic, one made-up teacher context with ${DEMO_A.V} possible next symbols). At the plain setting the top symbol gets ${pct(a.t1.top)} and the rest share ${pct(a.t1.rest)}. At T = ${DEMO_A.tempHigh} the top gets ${pct(a.t4.top)} and the rest ${pct(a.t4.rest)}: the wrong answers are easier to see and compare.</p>`,
    ],
    callout: { kind: 'insight', text: 'A student trained on soft targets sees how the teacher ranks every wrong answer, not only which answer was right.' },
    changes: [['+', 'train on the teacher\'s distribution']], metrics: chips('copy the odds', 'teacher passes', 'richer signal'),
    scene: () => tableCard('One teacher answer, toy', [['setting', 14, 'start'], ['top symbol', 262, 'end'], ['the rest', 406, 'end']], [
      ['T = plain', pct(a.t1.top), pct(a.t1.rest)], [`T = ${DEMO_A.tempHigh}`, pct(a.t4.top), pct(a.t4.rest)],
    ], pct(a.t4.top), 1),
  },
  {
    short: 'Toy: soft vs hard', chapter: 'concept', title: 'Toy run: soft targets against sampled labels',
    body: [
      `<p>A tiny test of "richer signal". The teacher is a fixed table of next-symbol odds for ${DEMO_A.C} contexts. The student is a table of scores it must learn. Run one: after each update the student sees one label drawn at random from the teacher's odds (what plain text gives you). Run two: it sees the teacher's odds themselves. Same learning rate, same number of updates. We measure <b>KL divergence</b> (${FORMULA.kl}): zero means the student's odds equal the teacher's. Untrained, the toy's KL is ${f3(a.untrained)}.</p>`,
      `<p>${a.rows.map((r) => `After ${r.k} examples per context: sampled labels ${f3(r.hard)}, soft targets ${f3(r.soft)}.`).join(' ')} The gap opens as training goes on: at ${last.k} examples soft targets are ${times(last.ratio)} closer. Our reading: random labels add noise that keeps the student from settling, and soft targets contain none.</p>`,
      `<p>What this does not show: the size of the gain on a real model. Here the student has no size limit, only noise to fight. A real student is also limited by its size, and the teacher is never a clean table. The Gemma 2 ablation, two steps on, is the real test.</p>`,
    ],
    callout: { kind: 'warn', text: 'A toy shows why soft targets can help, not how much they help a real model.' },
    changes: [['~', 'soft targets settle faster than sampled labels']], metrics: chips('same updates', `${times(last.ratio)} closer`, 'in this toy only'),
    scene: () => tableCard('KL to the teacher (lower is closer)', [['examples each', 14, 'start'], ['sampled', 262, 'end'], ['soft', 406, 'end']], a.rows.map((r) => [String(r.k), f3(r.hard), f3(r.soft)]), times(last.ratio), 2),
  },
  {
    short: 'Teacher bill', chapter: 'concept', title: 'The teacher is not free',
    body: [
      `<p>Soft targets make each token more useful, but the teacher has to produce its odds for every training token. By the rule in lesson 7.13, "${say('flops')}". Training the student costs ${SIX} per student parameter per token. If the teacher runs forward on each token, it adds ${INF} per teacher parameter per token. So the extra bill is: ${FORMULA.cost}. Our arithmetic.</p>`,
      `<p>Gemma 2 trained its ${bn(g.nS)} model on ${tn(GEMMA.tok.b9, 0)} tokens, and its ablation says: "${say('gemmaTarget')}" Counting parameters from its Table 2 (embeddings included), that pair is ${bn(g.nT)} and ${bn(g.nS)}. Ratio:  ${EXPR.gemmaCost()}. The teacher's passes would cost about as much as the student's own training, so the run costs ${times(g.total, 2)} a plain run. The report does not say whether the teacher runs live or its outputs are stored, so "run live" is our assumption.</p>`,
      `<p>Our own example, not a published run: Chinchilla 70B (lesson 7.5) as teacher for an ${bn(c.student, 0)} student on its ${tn(c.d, 1)} tokens gives ${f2(c.extra)}, so ${times(c.total, 2)} a plain run. The bigger the gap between teacher and student, the more the teacher costs. And the teacher's own training bill is not counted at all.</p>`,
    ],
    callout: { kind: 'warn', text: 'Distillation adds the teacher\'s forward passes to every training token. The size gap decides how much.' },
    changes: [['+', 'a teacher cost per training token']], metrics: chips('teacher on each token', `${times(g.total, 2)} a plain run`, 'if run live'),
    scene: () => barsCard('Cost vs a plain run (our arithmetic)', [
      { label: 'plain run', v: 1, text: times(1, 2), color: COL.own },
      { label: 'Gemma', v: g.total, text: times(g.total, 2), color: COL.changed },
      { label: 'Chinchilla', v: c.total, text: times(c.total, 2), color: COL.changed },
    ], times(c.total, 2)),
  },
  {
    short: 'Gemma 2', chapter: 'concept', title: 'A real case: Gemma 2 distils for the whole run',
    body: [
      `<p>The Gemma 2 report: "${say('gemmaTok')}" The report says the two smaller models are trained with distillation instead of next-token prediction. Counting parameters from its Table 2 (embeddings included, our arithmetic), the smallest model sees ${fmtInt(Math.round(g.ratio2))} tokens per parameter: ${times(g.over2, 0)} the rule of ${RATIO} from lesson 7.5. Our reading: with a teacher, the long overtraining of lesson 7.13 is still the plan.</p>`,
      `<p>Its own test is its Table 6, quoted here as the paper prints it, caption included: "${say('gemmaT6')}" That is an average of three benchmarks: ${f1(GEMMA.t6.scratch)} from scratch against ${f1(GEMMA.t6.distilled)} distilled, ${f1(g.gain)} points more. The paper adds: "${say('gemma500')}"</p>`,
      `<p>Read it with care. This is one size (${bn(GEMMA.t6.size, 0)}), one teacher (${bn(GEMMA.t6.teacher, 0)}), one token budget, three benchmarks. It tells us distillation beat scratch there, at ${fmtInt(g.over500)} tokens per parameter. It does not tell us the gain at the rule of ${RATIO}, nor how long the from-scratch model would need to catch up.</p>`,
    ],
    callout: { kind: 'insight', text: 'In the Gemma 2 ablation the distilled small model beat the same model trained from scratch on the same tokens.' },
    changes: [['~', 'a real ablation, one size and one budget']], metrics: chips('same tokens', `${f1(GEMMA.t6.scratch)} to ${f1(GEMMA.t6.distilled)}`, 'three benchmarks'),
    scene: () => barsCard('Three-benchmark average', [
      { label: 'from scratch', v: GEMMA.t6.scratch, text: f1(GEMMA.t6.scratch), color: COL.own },
      { label: 'distilled', v: GEMMA.t6.distilled, text: f1(GEMMA.t6.distilled), color: COL.hit },
    ], f1(g.gain)),
  },
  {
    short: 'Pruning', chapter: 'concept', title: 'Pruning: cut parts out, keep the useful ones',
    body: [
      `<p>Pruning removes parts of a trained model. The Minitron paper (NVIDIA, pruning Nemotron models): "${say('miniStruct')}". Here a block is a whole neuron in a feed-forward layer, an attention head or an embedding channel. Our reading: removing whole blocks leaves a smaller dense matrix, while removing single weights leaves holes in a matrix of the same size.</p>`,
      `<p>Which blocks to cut? Their method: "${say('miniAct')}". A <b>calibration set</b> is a small sample of text used only to measure; "forward passes only" means no gradients, so it is cheap.</p>`,
      `<p>Our toy of the same idea: a layer with ${DEMO_B.h} hidden neurons, keep ${DEMO_B.keep}, no retraining. Mean error of the layer's output over ${b.runs} random networks (our arithmetic): keep the most active neurons ${pct(b.mean.act)}; keep random ones ${pct(b.mean.rnd)}; keep the least active ${pct(b.mean.low)}. Activity ranking beat random in ${b.wins} of ${b.runs} networks. But ${pct(b.mean.act, 0)} error is still large: a pruned model is not ready until it is retrained.</p>`,
    ],
    callout: { kind: 'tip', text: 'Score each block by how active it is on a small sample, cut the lowest, and expect the result to need retraining.' },
    changes: [['+', 'rank blocks by activation, cut the lowest']], metrics: chips('rank and cut', 'a forward-only sample', `${pct(b.mean.act, 0)} error, toy`),
    scene: () => barsCard('Output error, half the neurons cut', [
      { label: 'most active', v: b.mean.act, text: pct(b.mean.act), color: COL.hit },
      { label: 'random', v: b.mean.rnd, text: pct(b.mean.rnd), color: COL.mixed },
      { label: 'least active', v: b.mean.low, text: pct(b.mean.low), color: COL.changed },
    ], pct(b.mean.act)),
  },
  {
    short: 'Retrain', chapter: 'concept', title: 'Retrain the pruned model with distillation',
    body: [
      `<p>The pruned model is then retrained, and the retraining uses distillation with the original as the teacher: "${say('miniKld')}" (their list of best practices; KLD is the KL divergence from the earlier toy). The two routes meet here.</p>`,
      `<p>Their Table 1 prunes the large Nemotron-4 model to the size of Nemotron-3 8B and retrains on about ${bn(MINI.retrain)} tokens. Language-model validation loss afterwards (lower is better): width pruning (cut neurons, heads and embedding channels) ${f3(MINI.t1.width)}, depth pruning (cut whole layers) ${f3(MINI.t1.depth)}, a model trained from a random start (the table's last row) ${f3(MINI.t1.scratch)}. The paper's caption: "${say('miniWidth')}" Judge a pruning choice by the retrained number. In the same table, pruning all four axes started with a lower distillation loss than width pruning (${f2(MINI.t1.allBefore)} against ${f2(MINI.t1.widthBefore)}) but finished behind it (${f3(MINI.t1.all)} against ${f3(MINI.t1.width)} validation loss).</p>`,
      `<p>Our reading: the pruned model keeps what the big model learned, so ${fmtInt(Math.round(MINI.retrain / 1e6))} million tokens bring it far past that random-start model. That is the case for pruning. The case against: you need a big model first, and you inherit its shape.</p>`,
    ],
    callout: { kind: 'insight', text: 'After a short retraining the pruned model is far better than the random-start model in the same table, and width pruning beat depth pruning.' },
    changes: [['~', 'judge pruning after retraining']], metrics: chips('prune then distil', `${f3(MINI.t1.width)} loss`, `vs ${f3(MINI.t1.scratch)} fresh`),
    scene: () => barsCard('Validation loss after retraining (lower better)', [
      { label: 'prune width', v: MINI.t1.width, text: f3(MINI.t1.width), color: COL.hit },
      { label: 'prune depth', v: MINI.t1.depth, text: f3(MINI.t1.depth), color: COL.mixed },
      { label: 'from scratch', v: MINI.t1.scratch, text: f3(MINI.t1.scratch), color: COL.changed },
    ], f3(MINI.t1.width)),
  },
  {
    short: 'A family', chapter: 'concept', title: 'One big model, several smaller ones',
    body: [
      `<p>The Minitron paper makes two smaller models from one big one. It reports that the method "${say('miniFew')}", and for the three-model family: "${say('miniFam')}". Their per-step training FLOPs for the big, middle and small models (batch size as the paper states) are ${MINI.family.map(sci1).join(', ')}, and they assume each model gets the same token count, steps and batch size.</p>`,
      `<p>Our arithmetic: ${FORMULA.saving} gives ${times(fam.saving, 2)}, matching their ${times(MINI.saving)}. And it cannot pass ${times(fam.bound, 2)}, because the big model is still trained in full. If a family is the plan, the first model is paid for in full and the others are cheap. If you only want one small model, no such saving applies: you still need the big one.</p>`,
      `<p>The shape change (their Table 5): hidden size ${arch.teacher.hidden} to ${arch.m8.hidden} to ${arch.m4.hidden}, feed-forward width ${arch.teacher.mlp} to ${arch.m8.mlp} to ${arch.m4.mlp}, while the layer count stays the same. Their Table 3 lists the training tokens of other small models next to the ${MINI.tokens4b[MINI.tokens4b.length - 1][1] / 1e9} billion used for the small Minitron model. Next to each, in brackets, is how many times more tokens it used than the small Minitron model: ${mi.tokenRatios.map((r) => `${r.name} ${tn(r.d)} (${times(r.ratio, 0)})`).join(', ')}. This counts tokens, not quality, and each model used its own data and recipe.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pruning pays most when you want several sizes from one big model.' },
    changes: [['+', 'a family from one big model']], metrics: chips('one big model', `${times(fam.saving, 2)} family saving`, `bound ${times(fam.bound, 2)}`),
    scene: () => tableCard('Layer widths, big to small', [['model', 14, 'start'], ['hidden', 230, 'end'], ['feed-forward', 320, 'end'], ['params', 406, 'end']], [
      ['large', String(arch.teacher.hidden), String(arch.teacher.mlp), bn(arch.teacher.params)],
      ['middle', String(arch.m8.hidden), String(arch.m8.mlp), bn(arch.m8.params, 2)],
      ['small', String(arch.m4.hidden), String(arch.m4.mlp), bn(arch.m4.params, 2)],
    ], times(fam.saving, 2), 2),
  },
  {
    short: 'Qwen3', chapter: 'concept', title: 'Distillation after pretraining: Qwen3',
    body: [
      `<p>Our running model for Track 5, Qwen3-8B, is itself a student. The Qwen3 report: its distillation pipeline covers "${say('qwenWho')}". MoE means mixture of experts, a model that uses only part of its weights for each token. The recipe has two phases. First the student learns from answers the teacher wrote (off-policy). Then the student writes its own answers (on-policy), and: "${say('qwenOn')}"</p>`,
      `<p>Why bother? The report compares two ways to go on from the same off-policy distilled checkpoint of that model: "${say('qwenT21')}" Reinforcement learning: ${QWEN.aime24.rl} on its first math exam, ${fmtInt(QWEN.gpuRl)} GPU hours. On-policy distillation: ${QWEN.aime24.kd}, ${fmtInt(QWEN.gpuKd)} GPU hours (about ${times(q.ratio, 1)} fewer, our arithmetic). The text: "${say('qwenTenth')}". The report restricts that comparison to math and code queries.</p>`,
      `<p>This is post-training, so it is the idea of soft targets used later in the pipeline. Our reading: the cheapness comes from the teacher already having done the hard exploring; the student copies a result. The paper's gain is for one student and one task family, as reported by its authors.</p>`,
    ],
    callout: { kind: 'insight', text: 'On Qwen3-8B, from the same checkpoint, on-policy distillation scored higher than reinforcement learning on the math exams listed and used about a tenth of the GPU hours (math and code only).' },
    changes: [['~', 'distillation used in post-training too']], metrics: chips('copy the teacher', `${fmtInt(QWEN.gpuKd)} GPU hours`, `vs ${fmtInt(QWEN.gpuRl)} for RL`),
    scene: () => tableCard('Qwen3-8B, math and code, as reported', [['method', 14, 'start'], ['first exam', 262, 'end'], ['GPU hours', 406, 'end']], [
      ['reinforce', String(QWEN.aime24.rl), fmtInt(QWEN.gpuRl)], ['distil', String(QWEN.aime24.kd), fmtInt(QWEN.gpuKd)],
    ], times(q.ratio, 1), 1),
  },
  {
    short: 'Costs and keeps', chapter: 'result', title: 'What each route costs and keeps',
    body: [
      `<p><b>Distillation</b> costs the teacher's forward passes on every training token (${times(g.total, 2)} a plain run in our Gemma-sized example) and needs a teacher whose outputs you may use. It keeps the teacher's odds over every answer, in a student of any shape you choose.</p>`,
      `<p><b>Pruning</b> costs a short retraining (about ${fmtInt(Math.round(MINI.retrain / 1e6))} million tokens in the ablation above, and ${fmtInt(MINI.tokens4b[MINI.tokens4b.length - 1][1] / 1e9)} billion for the small Minitron model) and needs the big model's weights. It keeps what the big model learned, in the big model's shape, narrower. Both routes start from a model someone already paid to train, and neither answers the question of whether a model you could not afford to train from scratch is worth building: that bill is still there.</p>`,
      `<p>Our reading for lesson 7.13's question: if a good teacher exists, a small model can be trained far past the rule of ${RATIO} tokens per parameter with distillation, as Gemma 2 did, or can be cut from the big model, as Minitron did. Quantization (lesson 7.14) is a different way to a smaller model, which that lesson covers.</p>`,
    ],
    callout: { kind: 'tip', text: 'Distil when you can run a teacher on every token. Prune when you have the big model\'s weights and want several sizes.' },
    changes: [['+', 'a rule for choosing a route']], metrics: chips('a teacher or weights', 'passes or retraining', 'a smaller model'),
    scene: () => textCard('What each route costs and keeps', ['distil: costs teacher passes, keeps its odds', 'prune: costs retraining, keeps its shape', 'both need a big model first'], 'costs and keeps'),
  },
];

export const lesson = {
  id: 't7-distil-prune', number: '7.13a', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Small models from big ones: distil and prune',
  summary: 'How a small model can be made from a big one by distillation or pruning, what the teacher costs, and what the papers report for Gemma 2, Minitron and Qwen3.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.14 Quantization and scale', nextHref: '#/7.14/1',
  metrics: [{ key: 'idea', label: 'Idea' }, { key: 'cost', label: 'Cost' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What soft targets are', step: 2 },
    { text: 'What the teacher costs', step: 4 },
    { text: 'How pruning picks and retrains', step: 6 },
    { text: 'What each route costs and keeps', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-distil-prune.py', import.meta.url), 'The soft-target toy, the pruning toy, the teacher-cost ratio, and the family saving. Change the seed, the learning rate or the number of kept neurons and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-distil-prune/math.js'),
  },
};
