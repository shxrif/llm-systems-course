// Lesson 8.22: test-time compute. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-test-time-compute.mjs fails if one is).
import {
  story, quiz, say, TOY, METHOD_NAME, REPLY_TOKENS, LONGER, BIG, R_VALUES, EXPR, FORMULA, SOURCES, CHECKED, WORK, DEEPER, rlStory, passAt,
  fmtMs, fmtInt, fmtGB, fmtS, pct, times, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), rl = rlStory(), t = s.t, B = t.byBin, O = t.overall, NS = TOY.ns, NL = NS[NS.length - 1], LAST = NS.length - 1;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const tflop = (x) => `${(x / 1e12).toFixed(1)} TFLOP`;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Think longer, or buy a bigger model?',
    body: [
      `<p><b>Test-time compute</b> is the work a model does while it answers, as opposed to the work spent training it. You can raise it three ways: let the model write a longer chain of thought, sample many replies and pick one, or skip all that and use a bigger model.</p>`,
      `<p>Our toy model below gets ${pct(O[0].oracle)} of ${fmtInt(t.problems)} questions right on one try. We will see how far sampling and picking can lift that, what picks well, and what it costs on our running example, Qwen3-8B on one H100.</p>`,
      `<p>The honest answer is "it depends on how hard the question is and how good your picker is". The rest of the lesson makes that precise.</p>`,
    ],
    callout: { kind: 'insight', text: 'Training compute is paid once. Test-time compute is paid on every question.' },
    changes: [['+', 'compute spent at answer time']], metrics: chips('answer time', 'on every question', 'can beat a bigger one'),
    scene: () => textCard('Three ways to buy accuracy', ['longer thinking: more tokens per reply', 'many samples: more replies per question', 'bigger model: more weights, always paid'], 'spend it at answer time'),
  },
  {
    short: 'Three knobs', chapter: 'concept', title: 'Longer, wider, or search',
    body: [
      `<p>A <b>sample</b> is one reply drawn at random from the model. Sampling many replies in parallel is "wider". Writing one longer reply, or revising an earlier one, is "longer" (the paper calls this sequential). Searching means growing answers step by step and keeping the promising ones.</p>`,
      `<p>To choose among samples you need a <b>picker</b>. Three kinds: an exact <b>checker</b> (unit tests, a known answer), a <b>majority vote</b> (the most common final answer wins), or a <b>verifier</b> (a trained model that scores a reply).</p>`,
      `<p>Hugging Face's open recipes cover search against verifiers: "${say('salSearch')}" Their list of methods: "${say('salMethods')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Say which picker you use: the same samples give very different results with different pickers.' },
    changes: [['+', 'sample, picker']], metrics: chips('sampling and picking', 'N times the compute', 'depends on the picker'),
    scene: () => tableCard('What each knob costs', [['knob', 14, 'start'], ['you pay in', 406, 'end']], [
      ['longer thinking', 'time, tokens'], ['many samples', 'compute, cache memory'], ['verifier', 'a second model'], ['bigger model', 'weights, always'],
    ], 'three knobs, three bills', 1),
  },
  {
    short: 'Coverage', chapter: 'concept', title: 'Coverage: the ceiling for any picker',
    body: [
      `<p><b>Coverage</b> is the share of questions where at least one sample is right. In Brown et al.'s words: "${say('coverage')}" With an exact checker, such as unit tests, coverage is what you get. For code it is the same as pass@k: "${say('passk')}"</p>`,
      `<p>If one sample is right with chance p, then N samples contain a right one with chance ${raw(FORMULA.cover)}. In our toy this lifts the average from ${pct(O[0].cover)} to ${pct(O[1].cover)} with ${NS[1]} samples, ${pct(O[2].cover)} with ${NS[2]} and ${pct(O[3].cover)} with ${NL}. Our simulation, with a checker, gives ${pct(O[0].oracle)}, ${pct(O[1].oracle)}, ${pct(O[2].oracle)} and ${pct(O[LAST].oracle)} (random draws, so it differs a little from the formula; the scene shows the simulated numbers).</p>`,
      `<p>A published example, with an exact checker: "${say('swe')}" (SWE-bench Lite, DeepSeek-Coder-V2-Instruct, repeated sampling from Brown et al.).</p>`,
      `<p>Without the answer key (maths with no known answer, open questions) coverage is only a ceiling. Brown et al.'s oracle check for GSM8K and MATH says so: "${say('oracle')}" Lesson 8.19 used such a checker as a reward.</p>`,
    ],
    callout: { kind: 'insight', text: 'Coverage can only grow with samples. Whether you reach it depends on the picker.' },
    changes: [['+', `${pct(O[0].oracle)} to ${pct(O[LAST].oracle)} with a checker`]], metrics: chips('checker', `${NL} samples`, `${pct(O[LAST].oracle)} right (toy)`),
    scene: () => barsCard('Right with an exact checker (toy)', NS.map((n, i) => ({ label: `${n} samples`, v: O[i].oracle, text: pct(O[i].oracle), color: COL.hit })), 'coverage keeps rising'),
  },
  {
    short: 'Vote', chapter: 'concept', title: 'Majority vote: only if the right answer is common',
    body: [
      `<p>Self-consistency is the vote. The paper's description: "${say('selfCons')}" Its idea: "${say('selfIdea')}"</p>`,
      `<p>Voting works when the right answer is the most common one. Our toy makes it fail on purpose, as real questions can: a wrong answer can be written in the same way often. Here one wrong answer takes ${pct(TOY.wrong[0], 0)} of the wrong samples. In the very hard group a right answer has chance ${pct(B[4].p, 0)} per sample, that wrong answer ${pct(s.topWrong, 1)}, so voting picks it.</p>`,
      `<p>Results at ${NL} samples: easy ${pct(B[0].byN[LAST].vote)}, middle ${pct(B[2].byN[LAST].vote)}, hard ${pct(B[3].byN[LAST].vote)}, very hard ${pct(B[4].byN[LAST].vote)}. Average ${pct(O[LAST].vote)}, against coverage ${pct(O[LAST].oracle)}. Brown et al. saw the same kind of plateau: "${say('plateau')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Voting helps only where the right answer already wins most draws.' },
    changes: [['~', `vote ${pct(O[LAST].vote)} vs coverage ${pct(O[LAST].oracle)}`]], metrics: chips('final answers', `${NL} samples`, `${pct(O[LAST].vote)} right (toy)`),
    scene: () => barsCard(`Vote, ${NL} samples (toy)`, B.map((b) => ({ label: b.name, v: b.byN[LAST].vote, text: pct(b.byN[LAST].vote), color: b.byN[LAST].vote > 0.5 ? COL.hit : COL.changed })), 'vote fails on hard ones'),
  },
  {
    short: 'Verifier', chapter: 'concept', title: 'A verifier: sample many, pick the top-scored',
    body: [
      `<p>A <b>verifier</b> is a model trained to judge whether a reply is right. Cobbe et al. used one on school maths (GSM8K): "${say('cobbeVerifier')}" Their result: "${say('cobbe30')}" Both models are from the GPT-3 family; the comparison is theirs, on GSM8K.</p>`,
      `<p>Our toy verifier accepts a right sample with chance ${pct(TOY.tpr, 0)} and a wrong one with chance ${pct(TOY.fpr, 0)}. Best-of-N takes the first accepted sample, or the first sample if none passes. At ${NL} samples it gets ${pct(O[LAST].verifier)} on average, more than the vote (${pct(O[LAST].vote)}), less than the checker (${pct(O[LAST].oracle)}).</p>`,
      `<p>Why less? In the hard group a sample is right with chance ${pct(B[3].p, 0)}. Of all samples drawn, ${pct(s.hardRate.right, 0)} are right and accepted, and ${pct(s.hardRate.wrong, 0)} are wrong and accepted: the rare right samples are drowned by false alarms. Real verifiers are not this simple; this shows the shape of the problem.</p>`,
    ],
    callout: { kind: 'insight', text: 'A verifier lifts the floor, but its error rate caps the result on hard questions.' },
    changes: [['+', `verifier ${pct(O[LAST].verifier)} at ${NL} samples`]], metrics: chips('second model', `scores ${NL} replies`, `${pct(O[LAST].verifier)} right (toy)`),
    scene: () => barsCard(`Verifier, ${NL} samples (toy)`, B.map((b) => ({ label: b.name, v: b.byN[LAST].verifier, text: pct(b.byN[LAST].verifier), color: COL.mixed })), 'the picker sets the cap'),
  },
  {
    short: 'By group', chapter: 'concept', title: 'The same samples, three pickers, five groups',
    body: [
      `<p>Here is the whole toy at ${NL} samples. Each cell is the share of questions answered right, over ${fmtInt(t.total)} runs per group (our simulation, seeded).</p>`,
      `<p>Easy questions are solved by nearly every picker. In the middle group the vote has stopped helping (${pct(B[2].byN[LAST].vote)}) while the verifier is at ${pct(B[2].byN[LAST].verifier)}. In the very hard group coverage is ${pct(B[4].byN[LAST].oracle)} but the verifier gets only ${pct(B[4].byN[LAST].verifier)} and the vote ${pct(B[4].byN[LAST].vote)}.</p>`,
      `<p>An average over groups would hide this. Report accuracy by difficulty, as Snell et al. do with their difficulty groups.</p>`,
    ],
    callout: { kind: 'tip', text: 'Always split results by difficulty before deciding that a method works.' },
    changes: [['~', 'averages hide the hard groups']], metrics: chips('per group', 'same samples', 'different winners'),
    scene: () => tableCard(`Right at ${NL} samples (toy)`, [['group', 14, 'start'], ['checker', 220, 'end'], ['vote', 310, 'end'], ['verifier', 406, 'end']],
      B.map((b) => [b.name, pct(b.byN[LAST].oracle), pct(b.byN[LAST].vote), pct(b.byN[LAST].verifier)]), 'three pickers, five groups', 4),
  },
  {
    short: 'Hard questions', chapter: 'concept', title: 'What the compute-optimal paper found',
    body: [
      `<p>Snell et al. studied this with a verifier on a harder maths set. Setup: "${say('snellSetup')}". Their headline, from a FLOPs-matched comparison (FLOPs are floating-point operations, a count of arithmetic work; matched means the same total as the bigger model): "${say('snellMain')}" The condition matters: "${say('snellCond')}"</p>`,
      `<p>They also found: "${say('snellHard')}" Their picker choice depends on the question: "${say('snellBeam')}" Choosing the method per difficulty, "${say('snell4x')}"</p>`,
      `<p>Our reading: the toy shows the same shape. Where a question is solved sometimes, samples plus a picker help a lot. Where it is almost never solved, they do not, and training a stronger model is the lever.</p>`,
    ],
    callout: { kind: 'insight', text: 'Test-time compute helps most on questions the model sometimes gets right.' },
    changes: [['+', 'helps in the middle'], ['-', 'little help on the hardest']], metrics: chips('per question', 'depends on difficulty', 'no free lunch'),
    scene: () => textCard('Where test-time compute pays', ['easy: one sample is already right', 'in the middle: samples and a picker help', 'almost never solved: little benefit', 'there, train a stronger model'], 'depends on difficulty'),
  },
  {
    short: 'RL and pass@k', chapter: 'concept', title: 'Does RL add new ability, or sharpen sampling?',
    body: [
      `<p><b>RLVR</b> is reinforcement learning with verifiable rewards: the model trains on questions that have an exact checker, and a right final answer earns a reward. The question is whether this teaches the model things it could not do, or only makes answers it could already find come up more often. The test is pass@k, which Yue et al. define so: "${say('yuePassk')}" It is coverage, as defined earlier in this lesson, with a checker.</p>`,
      `<p>Their setup: "${say('yueSetup')}" The RL models are released ones that "${say('yueReward')}" They compare each base model with its RL-trained version at small k and at large k. At small k: "${say('yueGap')}" At large k: "${say('yueLarge')}" One example from the paper: "${say('yueMinerva')}" Their summary: "${say('yueNew')}" and "${say('yueBound')}"</p>`,
      `<p>Our toy copies the shape, with a second set of seeded draws over the same five groups. Our RL copy makes likely questions more likely and gives up on questions the base model almost never solves. It is built this way on purpose, so it shows the shape and proves nothing about real models. On ${passAt(NS[0])} the RL copy wins, ${pct(rl.first.rl)} against ${pct(rl.first.base)}. On ${passAt(NL)} the base wins, ${pct(rl.last.base)} against ${pct(rl.last.rl)}. The curves cross at ${rl.cross.k} samples.</p>`,
      `<p>Our reading: for one-shot answers RL helps, because it sharpens sampling. For many samples checked by an exact checker, look at the base model's pass@k before you pay for RL. The paper's claim is about current RL methods and the models it tested: "${say('yueLimit')}" It also reports that "${say('yueDistill')}", which is a different recipe.</p>`,
    ],
    callout: { kind: 'insight', text: 'Pass@k at small k measures sharpness. Pass@k at large k measures what the model can reach at all.' },
    changes: [['+', 'sharper at one sample'], ['-', 'narrower at many samples']], metrics: chips('base vs RL model', 'many samples each', 'base catches up'),
    scene: () => tableCard('Right with a checker (toy)', [['samples', 14, 'start'], ['base', 250, 'end'], ['RL model', 406, 'end']],
      rl.rows.map((r) => [passAt(r.k), pct(r.base), pct(r.rl)]), 'RL leads at one, base at many', 2, rl.crossAt),
  },
  {
    short: 'Cost of N', chapter: 'concept', title: 'What N samples cost on Qwen3-8B and one H100',
    body: [
      `<p>Our running example: Qwen3-8B on one H100, lesson 5.12's floor model, a reply of ${REPLY_TOKENS} tokens. A floor is the least time the hardware could take, not a measurement. One step for ${NS[0]} chat takes ${fmtMs(s.one.step)}. For ${NL} chats in one batch it takes ${fmtMs(s.last.step)}, ${times(s.stepGrowth)} as long: the weights are read once for all of them (lesson 5.12).</p>`,
      `<p>Compute does not get that discount. One reply costs about ${tflop(s.one.flops)} (${FORMULA.flops}); ${NL} replies cost ${tflop(s.last.flops)}, ${times(s.flopsGrowth, 0)} as much. Each sample also keeps its own cache: ${fmtGB(s.last.kvBytes)} for ${NL} samples, on top of ${fmtGB(s.weightBytes)} of weights, ${fmtGB(s.memLast)} in all, which fits in the card. We did not count sharing the prompt's cache between samples (lesson 5.23), nor the verifier.</p>`,
      `<p>Our arithmetic. A real engine adds scheduling and sampling work, so measure before you plan on these numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Parallel samples cost little extra time but full compute and cache memory.' },
    changes: [['+', `${times(s.stepGrowth)} the time`], ['-', `${times(s.flopsGrowth, 0)} the compute`]], metrics: chips('one batch', `${fmtMs(s.last.step)} per step`, `${times(s.stepGrowth)} the time`),
    scene: () => tableCard('Floor on Qwen3-8B, H100 (our arithmetic)', [['samples', 14, 'start'], ['step', 160, 'end'], ['reply', 280, 'end'], ['compute', 406, 'end']],
      s.rows.map((r) => [String(r.n), fmtMs(r.step), fmtS(r.replyS), tflop(r.flops)]), 'time grows slowly, compute does not', 3),
  },
  {
    short: 'Longer vs wider', chapter: 'concept', title: 'Longer thinking costs time. More samples cost memory.',
    body: [
      `<p>The same compute can be spent two ways. A reply ${LONGER[1]} times longer needs ${LONGER[1]} times as many sequential steps: ${fmtS(s.longer[1].replyS)} instead of ${fmtS(s.longer[0].replyS)} on our floor. ${NS[1]} samples in parallel cost the same compute but take ${fmtS(s.rows[1].replyS)}. A reply ${LONGER[2]} times longer: ${fmtS(s.longer[2].replyS)}.</p>`,
      `<p>Our floor keeps the context fixed, so it understates the cost of long replies: a longer reply also reads a bigger cache at every step.</p>`,
      `<p>Which is better depends on the question. Snell et al.: "${say('snellSeq')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'If latency matters, sample in parallel. If memory matters, think longer.' },
    changes: [['+', 'longer = more time'], ['+', 'wider = more memory']], metrics: chips('one reply', `${fmtS(s.longer[2].replyS)} at ${LONGER[2]}× longer`, `${fmtS(s.rows[1].replyS)} for ${NS[1]} samples`),
    scene: () => barsCard('Time for the same compute (floor)', [
      { label: 'one reply', v: s.one.replyS, text: fmtS(s.one.replyS), color: COL.own },
      { label: `${NS[1]} samples`, v: s.rows[1].replyS, text: fmtS(s.rows[1].replyS), color: COL.mixed },
      { label: `${LONGER[1]}× longer`, v: s.longer[1].replyS, text: fmtS(s.longer[1].replyS), color: COL.changed },
    ], 'same compute, different time'),
  },
  {
    short: 'Bigger model', chapter: 'concept', title: 'Against a bigger model: match the FLOPs',
    body: [
      `<p>A forward pass costs about ${FORMULA.flops}. A model ${BIG} times bigger costs ${BIG} times as much per token, so ${BIG} samples of the same length from Qwen3-8B cost the same compute as one reply of that length from the ${BIG} times bigger model (ignoring the verifier). It also has to fit: ${EXPR.big} = ${fmtGB(s.big.bytes)} of weights, against ${fmtGB(s.gpuBytes)} of memory on an H100, so at least ${s.big.gpus} cards for the weights alone. Our arithmetic.</p>`,
      `<p>Snell et al. also count pretraining. A bigger model multiplies both the pretraining and the inference compute. To match it, the small model's inference compute can be multiplied by: ${raw(FORMULA.match)} (M is the size ratio). The ratio R is inference tokens over pretraining tokens, so a model that serves a lot has a large R.</p>`,
      `<p>With the paper's three values of R (${R_VALUES.join(', ')}) and M of ${BIG}, our arithmetic gives ${s.match.map((m) => times(m.m)).join(', ')}. The paper's conclusion: "${say('snellLoad')}" pretraining is the more effective way to improve performance.</p>`,
    ],
    callout: { kind: 'warn', text: 'Heavy use favours the bigger model: you pay for pretraining once but for samples forever.' },
    changes: [['~', `${BIG} samples equal ${BIG}× the weights in FLOPs`]], metrics: chips('compute budget', `${times(s.match[2].m)} to ${times(s.match[0].m)}`, 'depends on R'),
    scene: () => tableCard(`FLOPs match for ${BIG}× the weights (our arithmetic)`, [['R', 14, 'start'], ['inference multiple', 406, 'end']],
      s.match.map((m) => [String(m.R), times(m.m)]), 'more serving, fewer samples', 2),
  },
  {
    short: 'Thinking budgets', chapter: 'concept', title: 'Thinking budgets and overthinking',
    body: [
      `<p>A <b>thinking budget</b> is a cap on how many tokens a model may spend thinking before it must answer. The Qwen3 report builds it like this: "${say('q3Halt')}" The inserted text reads: "${say('q3Stop')}" The model then writes its answer from the thinking so far. Thinking Mode Fusion is the report's training stage that puts the "thinking" and "non-thinking" ways of answering into one model. The report says of the cap:"${say('q3Emerge')}"</p>`,
      `<p>What the cap buys, in the report's own setup: "${say('q3Setup')}" The figure is titled "${say('q3Fig')}" and the text says: "${say('q3Scale')}" It also sets a limit: "${say('q3Cap')}" So on those benchmarks, with that one model, a bigger budget helped as far as they tried.</p>`,
      `<p><b>Overthinking</b> is thinking that adds cost and no better answer. Chen et al. tested these models: "${say('ovModels')}" They compared them with plain models: "${say('ovConv')}" Their finding: models like these "${say('ovExtra')}." On the question "${say('ovQuestion')}" they report: "${say('ovTokens')}" They say the overthinking patterns "${say('ovAcc')}" and "${say('ovSimple')}." On their maths test sets, "${say('ovTrend')}."</p>`,
      `<p>The link to decode cost (lesson 5.12): each thinking token is one more decode step, and the steps of one chat cannot run side by side. On our floor for Qwen3-8B on one H100, a budget of ${fmtInt(s.budget[1].tokens)} tokens takes ${fmtS(s.budget[1].replyS)} for one chat and fills ${fmtGB(s.budget[1].kvBytes)} of cache. A budget of ${fmtInt(s.budget[2].tokens)} tokens takes ${fmtS(s.budget[2].replyS)} and ${fmtGB(s.budget[2].kvBytes)}. This is one chat; parallel chats multiply the cache, as the cost step showed. Our floor keeps the context fixed, so it understates the time. Our arithmetic.</p>`,
      `<p>Our reading: a budget caps the cost of one chat, but it does not choose which question deserves the thinking. The Qwen3 curve says a bigger cap helped. The overthinking paper says easy questions waste it. Both can be true, because the models, questions and setups differ. Measure your own easy group before you pick one cap for everything.</p>`,
    ],
    callout: { kind: 'insight', text: 'A thinking budget caps the cost of one chat. It does not say which question needed the thinking.' },
    changes: [['+', 'caps the worst case'], ['-', 'does not pick the question']], metrics: chips('one chat', `${fmtS(s.budget[2].replyS)} at the top cap`, 'a cap, not a choice'),
    scene: () => tableCard('One chat on Qwen3-8B, H100 (our arithmetic)', [['thinking', 14, 'start'], ['floor time', 210, 'end'], ['cache', 406, 'end']],
      s.budget.map((r) => [`${fmtInt(r.tokens)} tokens`, fmtS(r.replyS), fmtGB(r.kvBytes)]), 'time and cache grow with the cap', 2),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'When thinking longer beats a bigger model',
    body: [
      `<p>It tends to win when: the questions are ones the model sometimes gets right; you have a good picker (an exact checker, or a verifier you have tested by difficulty); you serve few queries per model trained, so R is small; and your latency budget allows the parallel batch or the longer chain.</p>`,
      `<p>It tends to lose when: the questions are almost never solved; the picker is weak (our toy's vote and verifier on the hard groups); you serve a great deal of traffic, so the samples are paid on every question; or latency is tight.</p>`,
      `<p>Everything here is small: a toy, papers on maths and code, and a floor model. Measure your own model, your own questions and your own picker. Next: merging models without training again (lesson 8.23).</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure coverage first. If it is low, samples cannot help; if it is high, test the picker.' },
    changes: [['+', 'coverage, picker, difficulty, load']], metrics: chips('your own data', 'coverage first', 'then picker'),
    scene: () => textCard('Before you buy test-time compute', ['measure coverage on real questions', 'test the picker by difficulty', 'count time, compute and cache', 'compare with a bigger model at equal FLOPs'], 'measure, then spend'),
  },
];

export const lesson = {
  id: 't8-test-time-compute', number: '8.22', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Test-time compute',
  summary: 'When sampling many replies, thinking longer or checking with a verifier beats a bigger model: coverage, majority vote, verifiers, the cost on Qwen3-8B and pass@k for a base model and its RL-trained version, the FLOPs match against a larger model, and thinking budgets and overthinking. Two small seeded toys plus seven papers.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.23 Merging models', nextHref: '#/8.23/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What coverage is and why it caps every picker', step: 3 },
    { text: 'Why a vote or a verifier can fail on hard questions', step: 5 },
    { text: 'What pass@k at small and large k says about RL', step: 8 },
    { text: 'What N samples cost on one H100', step: 9 },
    { text: 'How to compare with a bigger model at equal FLOPs', step: 11 },
    { text: 'What a thinking budget caps, and what overthinking is', step: 12 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-test-time-compute.py', import.meta.url), 'The toy: samples, a checker, a vote and a verifier, then the cost rows. Change the pass rates, the verifier rates or the number of samples and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-test-time-compute/math.js'),
  },
};
