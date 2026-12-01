// Lesson 8.27: Capstone, SFT then DPO. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-capstone-sft-then.mjs fails if one is).
import {
  story, quiz, say, TOY, PLAN, EXPR, CMD, SOURCES, CHECKED, WORK, DEEPER, TRL_VERSION,
  fmtInt, fmtGB, f1, f2, pct, pts, se2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), m = s.mem;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'what it is'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const verdict = (r) => (r.provedUp ? 'proved better' : r.provedDown ? 'proved worse' : 'not proved');
const range = (r) => `${pts(r.loPaired)} to ${pts(r.hiPaired)}`;

const steps = [
  {
    short: 'The task', chapter: 'problem', title: 'Two trainings, one card, and a claim to prove',
    body: [
      `<p>This capstone joins what the track built. <b>Supervised fine-tuning (SFT)</b> trains a model on written examples of good replies (lessons 8.3 and 8.4). <b>Direct preference optimization (DPO)</b> then trains it on pairs of a better and a worse reply, with no reward model (lesson 8.17). Both run through a <b>LoRA adapter</b>: two thin matrices added to a frozen model, so little is trained (lesson 8.7).</p>`,
      `<p>The job: take Qwen3-8B, run SFT and then DPO on one H100 (${PLAN.gpuGB} GB of memory, the datasheet figure for the SXM card), and then show that the result is really better. Two things can go wrong. The run may not fit, or may start DPO from the wrong model. And the "improvement" may be noise.</p>`,
      `<p>Nothing here ran on a GPU. The memory sums are our arithmetic, and the evaluation is a seeded toy of ${TOY.n} made-up problems. The library facts come from TRL ${TRL_VERSION}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Two questions: does it fit, and is the gain real. Both can be answered before you buy the GPU hours.' },
    changes: [['+', 'one model, one card, two stages, one claim']], metrics: chips('a capstone', `${PLAN.gpuGB} GB card`, 'a checked pipeline'),
    scene: () => textCard('The capstone in one view', [
      'start: Qwen3-8B',
      'stage one: SFT through an adapter',
      'stage two: DPO on better/worse pairs',
      'last: prove it beat the SFT model',
    ], 'fit it, then prove it'),
  },
  {
    short: 'The plan', chapter: 'concept', title: 'The pipeline, and what each stage needs',
    body: [
      `<p>Five steps, in order. First, load the base model in BF16 (two bytes per number). Second, train an adapter on SFT data with ${raw(CMD.sft)}. Third, hand the result to the DPO stage. Fourth, train on preference pairs with ${raw(CMD.dpo)}. Fifth, test the final model against the SFT model on problems neither saw in training.</p>`,
      `<p>Terms for DPO (lesson 8.17): the <b>policy</b> is the model being trained; the <b>reference</b> is a frozen copy it is measured against, here the SFT model. A <b>held-out</b> set is a set of prompts that appear in no training data.</p>`,
      `<p>Our reading: every stage hands something to the next one, and each hand-off is a place to make a quiet mistake: the wrong reference, a leaked test prompt, a learning rate copied from the other stage. The next steps take them one at a time.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the five steps down before coding. Most capstone bugs sit between two steps, not inside one.' },
    changes: [['+', 'five steps, three places to slip']], metrics: chips('a pipeline', 'five steps', 'one trained adapter'),
    scene: () => tableCard('Who hands what to whom', [['step', 14, 'start'], ['hands over', 406, 'end']], [
      ['base model', 'BF16 weights'],
      ['SFT stage', 'an adapter'],
      ['hand-off', 'the SFT model'],
      ['DPO stage', 'a better adapter'],
      ['evaluation', 'a verdict'],
    ], 'five steps, one chain', 2),
  },
  {
    short: 'Learning rates', chapter: 'concept', title: 'Stage one dials: do not reuse them for stage two',
    body: [
      `<p>The two TRL trainers ship different defaults. The SFT config says: "${say('sftLr')}" The DPO config says: "${say('dpoLr')}" In short (from the saved files): ${raw(EXPR.lrSft)}, ${raw(EXPR.lrDpo)}. Our reading: preference training should move a model by a small step, because every pair pulls one reply up and another down.</p>`,
      `<p>With adapters the advice changes. The DPO docs say: "${say('adapterLr')}" and show the figure ${raw(EXPR.lrAdapter)}. The reason, from the same docs: only new parameters are being learned.</p>`,
      `<p>Our reading: set the learning rate per stage and per method (full model or adapter), write it in your run notes, and never carry the SFT value into DPO by copy and paste. Lesson 8.3 shows how to read an SFT curve; lesson 8.17 shows what beta does.</p>`,
    ],
    callout: { kind: 'warn', text: 'A learning rate that suits SFT can be far too large for DPO. Set each stage on its own.' },
    changes: [['+', 'one learning rate per stage and method']], metrics: chips('three defaults', 'differ by stage', 'no copy and paste'),
    scene: () => textCard('Library defaults, TRL ' + TRL_VERSION, [EXPR.lrSft, EXPR.lrDpo, EXPR.lrAdapter, 'set them per stage'], 'one rate per stage'),
  },
  {
    short: 'Stage one fits', chapter: 'concept', title: 'The memory bill for the SFT stage',
    body: [
      `<p>Qwen3-8B in BF16 takes ${fmtGB(m.w1)} for the weights (the safetensors index). The adapter has ${fmtInt(m.na)} numbers at rank ${PLAN.rank} on all seven linear layers of every block (lesson 8.7). TRL's code says: "${say('fp32')}" Training one number also needs a gradient and two Adam numbers (lesson 1.6).</p>`,
      `<p>So ${raw(EXPR.state)}: ${fmtInt(m.na)} × ${m.perNumber} bytes = ${fmtGB(m.adapterState)} (our arithmetic). Weights plus adapter state: ${fmtGB(m.sft)}, ${pct(m.sftFrac)} of the card.</p>`,
      `<p>What this leaves out: the activations (the in-between values kept for the backward pass). They grow with batch size and sequence length. TRL's SFT and DPO configs turn on gradient checkpointing by default (recompute them instead of storing them), but we do not count them. So ${fmtGB(m.sft)} is a floor; the measured peak will be higher.</p>`,
    ],
    callout: { kind: 'tip', text: 'Adapters make the weights the big item. The trained part is under a gigabyte here.' },
    changes: [['+', 'weights + adapter state = a floor']], metrics: chips('SFT floor', fmtGB(m.sft), `${pct(m.sftFrac)} of the card`),
    scene: () => barsCard('Stage one, before activations (our arithmetic)', [
      { label: 'weights', v: m.w1, text: fmtGB(m.w1), color: COL.hit },
      { label: 'adapter state', v: m.adapterState, text: fmtGB(m.adapterState), color: COL.own },
      { label: 'SFT floor', v: m.sft, text: fmtGB(m.sft), color: COL.changed },
      { label: 'the card', v: m.card, text: fmtGB(m.card), color: COL.mixed },
    ], 'it fits with room', 330),
  },
  {
    short: 'Hand-off', chapter: 'concept', title: 'The hand-off: DPO must start from the SFT model',
    body: [
      `<p>DPO measures how far the policy moved away from its reference (lesson 8.17). If the reference is the plain base model, the whole SFT change counts as movement, and beta (the leash, lesson 8.14) pulls the model back toward a model you already left. The reference has to be the SFT model.</p>`,
      `<p>TRL ${TRL_VERSION} gives two safe ways. <b>Way A, continue the adapter.</b> The SFT docs say: "${say('continueSft')}" Given a pretrained adapter, the DPO trainer's code says: "${say('refAdapter')}" so the SFT adapter is the reference.</p>`,
      `<p><b>Way B, merge first.</b> Passing an adapter model and a new ${raw(CMD.peft)} together is refused. The error text says to first merge "${say('mergeUnload')}". (In PEFT the merge call is ${raw(CMD.merge)}.) DPO then starts from the merged SFT model, with a fresh adapter, and the reference is that merged model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Check the first DPO step (our reading): margin near zero, loss near the natural log of two. If the first loss is off, the reference is not your SFT model.' },
    changes: [['+', 'reference = the SFT model'], ['~', 'never DPO from the plain base']], metrics: chips('a hand-off', 'two safe ways', 'reference = SFT'),
    scene: () => textCard('Two safe hand-offs', [
      'A: continue the same adapter model',
      'B: merge, save, then add a new adapter',
      'both: the reference is the SFT model',
      'never: the reference is the base model',
    ], 'reference = the SFT model'),
  },
  {
    short: 'Stage two fits', chapter: 'concept', title: 'The memory bill for the DPO stage',
    body: [
      `<p>The reference costs no second copy of the weights when an adapter is used. TRL's code: "${say('peftRef')}" initial model. And for the call: "${say('omitRef')}" ${raw(CMD.ref)}. The "ref" adapter of way A is a frozen copy of the adapter only, ${fmtGB(m.refAdapter)} (our arithmetic).</p>`,
      `<p>What does grow: every pair is two sequences, and every token gets a score for each entry in the vocabulary (a word or word piece, called a token). ${raw(EXPR.logits)}. With ${PLAN.pairsPerStep} pairs per step (our choice), ${PLAN.maxLen} tokens at most (the DPOConfig docs say: "${say('maxLen')}") and a vocabulary of ${fmtInt(PLAN.vocab)} entries, that is ${fmtInt(m.tokens)} sequence positions and ${fmtGB(m.logits)} for one BF16 copy of the logits.</p>`,
      `<p>Total for the DPO step before activations: ${fmtGB(m.dpo)}, ${pct(m.dpoFrac)} of the card. If you kept a full second copy of the model as the reference instead: ${fmtGB(m.dpoRefCopy)}, ${pct(m.copyFrac)}. It still fits one H100 here; it would not on a small card. We count one copy of the logits only, so the real peak is higher.</p>`,
    ],
    callout: { kind: 'insight', text: 'With an adapter the reference is free. The new cost is the logits for twice as many sequences.' },
    changes: [['+', 'logits counted'], ['~', 'reference costs an adapter, not a model']], metrics: chips('DPO floor', fmtGB(m.dpo), `${pct(m.dpoFrac)} of the card`),
    scene: () => barsCard('Floors by our arithmetic', [
      { label: 'SFT step', v: m.sft, text: fmtGB(m.sft), color: COL.hit },
      { label: 'DPO step', v: m.dpo, text: fmtGB(m.dpo), color: COL.own },
      { label: 'full copy', v: m.dpoRefCopy, text: fmtGB(m.dpoRefCopy), color: COL.changed },
    ], 'the reference is free', 330),
  },
  {
    short: 'The exam', chapter: 'concept', title: 'Fix the exam before you train',
    body: [
      `<p>A coding assistant is judged by running its code. The HumanEval paper describes ${say('hand164')}, and defines a correct answer: "${say('correct')}". Because model code is untrusted, the authors write: "${say('sandbox')}". Our capstone borrows the idea, not the set: a toy of ${TOY.n} made-up problems, sized like it.</p>`,
      `<p>Three sets, written down first. The <b>target set</b>: the skill DPO is meant to improve. The <b>guard set</b>: an old skill that must not get worse (forgetting, lesson 8.6). And a <b>held-out</b> property: no problem in either set appears in the SFT data or the preference pairs. Our reading: a test prompt that was trained on measures memory, not skill.</p>`,
      `<p>Hidden in our toy: each problem has a chance that the SFT model solves it, and the DPO model's chance is shifted by a fixed amount. On the target set the true shift is ${pts(s.trueT)} points; on the guard set it is ${pts(s.trueG)} points. A real eval never shows you these numbers. The toy does, so we can check whether the method finds them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Decide the target set, the guard set and the held-out rule before the first training step.' },
    changes: [['+', 'target set, guard set, held-out rule']], metrics: chips('an exam', `${TOY.n} problems`, 'fixed before training'),
    scene: () => tableCard('Our toy exam (made up)', [['set', 14, 'start'], ['problems', 250, 'end'], ['true shift', 406, 'end']], [
      ['target set', fmtInt(TOY.n), pts(s.trueT) + ' points'],
      ['guard set', fmtInt(TOY.n), pts(s.trueG) + ' points'],
    ], 'hidden truth in the toy', 0),
  },
  {
    short: 'One run', chapter: 'concept', title: 'One run: DPO looks far ahead',
    body: [
      `<p>Run both models once on each of the ${TOY.n} target problems: one sample each, pass or fail (lesson 8.26 covers the judge side of evaluation). The SFT model solves ${pct(s.one.meanA)}, the DPO model ${pct(s.one.meanB)}, a difference of ${pts(s.one.diff)} points. The unit tests decide pass or fail, as in the paper.</p>`,
      `<p>The true shift we built in is ${pts(s.trueT)} points. The observed number is ${f1(s.one.diff / s.trueT)} times bigger. Why? One sample per problem is a coin flip weighted by the chance. Over ${TOY.n} problems the coin flips add up to noise of several points in either direction.</p>`,
      `<p>Our reading: a number from one run is a draw from a spread, not the truth. To say how wide the spread is, you need the standard error (next step) or reruns (the step after).</p>`,
    ],
    callout: { kind: 'warn', text: 'One run gave more than twice the true gain. A single score gap is a draw, not a measurement of the true gain.' },
    changes: [['+', 'one pass or fail per problem and model']], metrics: chips('one run', `${pts(s.one.diff)} points`, `true: ${pts(s.trueT)}`),
    scene: () => tableCard('The first run, target set (our toy)', [['model', 14, 'start'], ['solved', 406, 'end']], [
      ['SFT model', pct(s.one.meanA)],
      ['DPO model', pct(s.one.meanB)],
      ['difference', pts(s.one.diff) + ' points'],
    ], `${pts(s.one.diff)} looks big`, 2),
  },
  {
    short: 'Paired', chapter: 'concept', title: 'Paired differences and the interval',
    body: [
      `<p>Both models saw the same problems, so compare them problem by problem. Miller's error-bars paper lists the practice: "${say('pairedList')}". For each problem take the DPO score minus the SFT score. In our first run, ${fmtInt(s.one.onlyB)} problems only DPO solved, ${fmtInt(s.one.onlyA)} only SFT solved and ${fmtInt(s.one.same)} gave the same result. Only the first two groups move the difference.</p>`,
      `<p>The paper's paired formula: ${raw(EXPR.se)}. The interval: ${raw(EXPR.ci)}. Our first run: standard error ${se2(s.one.sePaired)} points, interval ${range(s.one)} points. The rule for proof: ${raw(EXPR.proof)}. This interval does lie above zero, but its width says the true shift could be anywhere from small to large.</p>`,
      `<p>Why paired is narrower: "${say('pairedMiss')}". It helps when, in Miller's words, "${say('easyHard')}" easy and which are hard. With one sample the gain is small (${f2(s.ratio)} times narrower than treating the scores as separate). With ${TOY.many} samples per problem, so each problem gets a score between zero and one instead of pass or fail, it is ${f2(s.ratioMany)} times.</p>`,
    ],
    callout: { kind: 'insight', text: 'Take the per-problem difference, then its standard error. Report the interval, not two scores.' },
    changes: [['+', 'per-problem differences'], ['+', 'a paired interval']], metrics: chips('an interval', range(s.one), `${se2(s.one.sePaired)} points SE`),
    scene: () => tableCard('Standard error of the difference (our toy)', [['samples each', 14, 'start'], ['separate', 250, 'end'], ['paired', 406, 'end']], [
      ['one', se2(s.one.seUn), se2(s.one.sePaired)],
      ['ten', se2(s.many.seUn), se2(s.many.sePaired)],
    ], 'pairing helps most with many draws', 1),
  },
  {
    short: 'Reruns', chapter: 'concept', title: 'Rerun it: how often is the claim proved?',
    body: [
      `<p>The toy lets us do what a real team cannot: rerun the whole eval ${fmtInt(TOY.reruns)} times with different random draws, same models, same problems. This is the <b>power</b> of the test: Miller writes that power concerns "${say('powerWhat')}" (the paper has a sample-size formula for it; we simulate instead).</p>`,
      `<p>With one sample per problem the observed difference ranged from ${pts(s.spread.lo)} to ${pts(s.spread.hi)} points. ${fmtInt(s.spread.wrongSign)} reruns had the wrong sign. The interval was above zero in only ${fmtInt(s.spread.up)} reruns, so our first run, which did prove it, was one of the lucky ones.</p>`,
      `<p>With ${TOY.many} samples per problem the range narrowed to ${pts(s.spread.loMany)} to ${pts(s.spread.hiMany)} points, and ${fmtInt(s.spread.upMany)} of ${fmtInt(TOY.reruns)} reruns proved it. No rerun showed DPO proved worse. More samples per problem, or more problems, buy power. (Our arithmetic on a toy: real power depends on the real spread of problem difficulty.)</p>`,
    ],
    callout: { kind: 'insight', text: 'Power is the share of reruns that prove a true gain. A weak test misses real gains and shows false ones.' },
    changes: [['+', 'reruns to measure power']], metrics: chips('power', `${fmtInt(s.spread.up)} of ${fmtInt(TOY.reruns)} proved`, `${fmtInt(s.spread.upMany)} with ${TOY.many} draws`),
    scene: () => barsCard('Reruns that proved DPO better', [
      { label: 'one: proved', v: s.spread.up, text: fmtInt(s.spread.up), color: COL.changed },
      { label: 'one: wrong', v: s.spread.wrongSign, text: fmtInt(s.spread.wrongSign), color: COL.mixed },
      { label: 'ten: proved', v: s.spread.upMany, text: fmtInt(s.spread.upMany), color: COL.hit },
    ], 'more draws, more power', 330),
  },
  {
    short: 'Report card', chapter: 'concept', title: 'The report card: three verdicts, in words',
    body: [
      `<p>Now write the verdicts. Target set with ${TOY.many} samples each: difference ${pts(s.many.diff)} points, interval ${range(s.many)}, so <b>${verdict(s.many)}</b>. The true shift is ${pts(s.trueT)}. The one-sample run on the same problems says <b>${verdict(s.one)}</b> too, with an interval of ${range(s.one)} points: proof of the sign is not proof of the size.</p>`,
      `<p>Guard set with one sample each: difference ${pts(s.guard.diff)} points, interval ${range(s.guard)}, so <b>${verdict(s.guard)}</b>. The true shift we built in is ${pts(s.trueG)}, a small loss that this interval is far too wide to see. "Not proved worse" does not mean "safe". Our reading: for the guard set, say how big a loss the test could have caught, and rerun it with more samples before you ship.</p>`,
      `<p>Always name the setup beside the verdict: which model, which set, how many problems, how many samples, which seed. A verdict without its setup cannot be rechecked.</p>`,
    ],
    callout: { kind: 'tip', text: 'Three words only: proved better, not proved, proved worse. Add the interval and the setup.' },
    changes: [['+', 'verdict per set, with its interval']], metrics: chips('verdicts', verdict(s.many), `guard: ${verdict(s.guard)}`),
    scene: () => tableCard('Report card (our toy, made-up problems)', [['set', 14, 'start'], ['difference', 250, 'end'], ['verdict', 406, 'end']], [
      ['target, ten draws', pts(s.many.diff), verdict(s.many)],
      ['guard, one draw', pts(s.guard.diff), verdict(s.guard)],
      ['target, one draw', pts(s.one.diff), verdict(s.one)],
    ], 'verdict plus setup', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The capstone checklist',
    body: [
      `<p>Before training: write the memory bill (weights ${fmtGB(m.w1)}, adapter state ${fmtGB(m.adapterState)}, logits ${fmtGB(m.logits)} in our plan), pick one learning rate per stage, and fix the target set, the guard set and the held-out rule. Our floors, ${fmtGB(m.sft)} for SFT and ${fmtGB(m.dpo)} for DPO, are floors by our arithmetic. Measure the real peak on a short run.</p>`,
      `<p>Between the stages: the DPO reference is the SFT model, by continuing the adapter or by merging first. Check the first DPO step. After training: score both models on the same problems, take per-problem differences, report the interval and the setup, and say whether it is proved better, not proved or proved worse.</p>`,
      `<p>Where this stops. Nothing here ran on a GPU and the problems are made up, so no claim is made about how much DPO helps a real model. The method is what carries over. The next track opens the model itself (lesson 9.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Fit, hand off, then prove it on paired differences. Write the setup beside every number.' },
    changes: [['+', 'a checked path from base model to verdict']], metrics: chips('all', 'fit, hand off, prove', 'paired intervals'),
    scene: () => textCard('Capstone checklist', [
      'memory bill written before the run',
      'one learning rate per stage',
      'reference = the SFT model',
      'same problems, paired intervals',
    ], 'prove it, in words'),
  },
];

export const lesson = {
  id: 't8-capstone-sft-then', number: '8.27', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Capstone: SFT then DPO',
  summary: `Run supervised fine-tuning and then DPO on Qwen3-8B on one H100: the memory bill for each stage, the hand-off that keeps the reference honest, and how to prove with paired differences that the result really improved, on a seeded toy and in TRL ${TRL_VERSION}.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '9.1 Five ways to look inside', nextHref: '#/9.1/1',
  metrics: [{ key: 'what', label: 'What' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The memory bill for both stages', step: 4 },
    { text: 'The hand-off: reference = SFT model', step: 5 },
    { text: 'Why one run proves nothing', step: 8 },
    { text: 'A report card with intervals', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-capstone-sft-then.py', import.meta.url), 'The memory bill for both stages on one H100, then a seeded paired evaluation of two models on the same made-up problems, with reruns. Change the true gain, the number of problems or the samples per problem and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-capstone-sft-then/math.js'),
  },
};
