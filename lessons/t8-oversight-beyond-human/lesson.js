// Lesson 8.25: Oversight beyond human labels. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-oversight-beyond-human.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, CHK, W2S, PAPER, STUDENTS,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (idea, needs, watch) => ({ idea: metric(idea, 'the idea'), needs: metric(needs, 'what it needs'), watch: metric(watch, 'what to watch') });
const ex = s.ex, sm = s.sm, byQ = s.byQ, nz = s.noisy, bl = s.blind;
const cols3 = (a, b, c) => [[a, 14, 'start'], [b, 250, 'end'], [c, 406, 'end']];
const cols4 = (a, b, c, d) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [d, 406, 'end']];
const up = (pair) => [`${pair[0]}%`, `${pair[1]}%`];

const steps = [
  {
    short: 'Judge limit', chapter: 'problem', title: 'Training on labels needs a judge who can tell',
    body: [
      `<p>Reinforcement learning from human feedback (lesson 8.9) trusts one thing: when a person compares two replies, the person can tell which is better. The OpenAI weak-to-strong paper puts it this way: methods like this ${qt('wsRlhf')}. Then the problem: ${qt('wsWeakly')}</p>`,
      `<p>Think of a model that writes a long program or a proof. A reader may be able to see that it compiles or that it looks neat, but not whether it is right. A judge who cannot tell good from bad hands out labels that are partly noise, and a model trained on them learns to look right to that judge.</p>`,
      `<p>This lesson covers two ideas for that problem, <b>debate</b> and <b>weak-to-strong</b> training, and uses two small toys of ours to show when each one helps and when it does not. Both toys are made up. They show shapes, not what a real language model does.</p>`,
    ],
    callout: { kind: 'warn', text: 'A label is only as good as the judge who gave it.' },
    changes: [['+', 'a judge weaker than the model it judges']], metrics: chips('the gap', 'a judge that can tell', 'where labels go wrong'),
    scene: () => textCard('The problem', [
      'the model gets better than its judge',
      'the judge can still give labels',
      'but the labels become partly guesses',
      'the model learns to please the guess',
    ], 'labels need a judge'),
  },
  {
    short: 'Scalable oversight', chapter: 'concept', title: 'Scalable oversight, and how to test it today',
    body: [
      `<p>The Anthropic paper on measuring progress defines <b>scalable oversight</b> as ${qt('bowOver')}. In plain words: how do you keep checking work you cannot fully check yourself?</p>`,
      `<p>The difficulty is how to test ideas for this today. The paper takes an idea from Cotra called sandwiching: ${qt('bowSandwich')}. People who are not experts then try to train or align the model to do the task reliably, and the experts are the check on how well that worked.</p>`,
      `<p>Our reading: each method in this lesson is tested the same way. A weaker judge stands in for the people, a stronger model stands in for the future model, and the known answers stand in for the experts.</p>`,
    ],
    callout: { kind: 'insight', text: 'Test oversight with a weak judge and a stronger model, where you still know the right answers.' },
    changes: [['+', 'a name for the problem'], ['+', 'a way to test it today']], metrics: chips('sandwiching', 'known answers', 'judge below model'),
    scene: () => textCard('A test setup', [
      'the judge: weaker than the model',
      'the model: stronger than the judge',
      'experts: set the right answers',
      'does the judge get good work out?',
    ], 'sandwich the model'),
  },
  {
    short: 'Checking', chapter: 'concept', title: 'Checking one step is easier than finding the flaw',
    body: [
      `<p>Here is our first toy. A written proof has ${CHK.n} steps. Half of the proofs hide a flaw. In most flawed ones one step is wrong. In the rest (${pct(CHK.joint)} of the flawed ones) every step is fine alone and the flaw is in how they fit together. Every setting here is made up by us.</p>`,
      `<p>A judge who checks every step is not allowed: that costs too much. Our judge checks ${CHK.m} steps picked at random, and says the proof is flawed if one of them is wrong. ${FORMULA.direct}: ${EXPR.seen}. So even when one step is wrong, this judge misses it most of the time. Over all proofs the exact accuracy is ${f3(ex.direct)}, only a little above the ${pct(ex.alwaysNo)} you get by always saying "no flaw". Our arithmetic.</p>`,
      `<p>Now change the job. Suppose someone has read the whole proof and points at one step and says "this one is wrong". The judge only has to check that one step. Checking is far cheaper than searching. That is the idea behind both methods below.</p>`,
    ],
    callout: { kind: 'insight', text: 'Finding a flaw can be hard. Checking a flaw that someone points at can be easy.' },
    changes: [['+', 'a judge that checks a few steps']], metrics: chips('check, not find', 'a checkable step', `direct ${pct(ex.direct)}`),
    scene: () => tableCard('Toy: a direct judge', cols3('what', 'value', ''), [
      ['steps in the proof', String(CHK.n), ''],
      ['steps checked', String(CHK.m), ''],
      ['sees a wrong step', pct(ex.seen), ''],
      ['accuracy overall', f3(ex.direct), ''],
    ], 'checking is cheap', 2),
  },
  {
    short: 'Debate', chapter: 'concept', title: 'Debate: a critic points, the judge checks',
    body: [
      `<p>Irving, Christiano and Amodei proposed <b>debate</b>. Their game: ${qt('irvGame')}. Our reading: because each debater wants to win, a debater who sees a flaw in the other's answer has a reason to point at it.</p>`,
      `<p>They also give an argument from complexity theory (the study of how hard problems are). Their claim is for judges who do only a modest, bounded amount of work (their words: ${qt('irvJudges')}): with optimal play, debate can answer harder questions than direct judging can. We did not check that argument, and they say themselves that ${qt('irvEmpirical')}.</p>`,
      `<p>In our toy, one debater is a critic who has read the whole proof. It names one step, and the judge checks only that step. We give the critic a skill of ${CHK.q}: when a step is wrong, it names the wrong one with that chance (a made-up setting). Exact accuracy is then ${f3(ex.debate)}, against ${f3(ex.direct)} for the direct judge, and the judge read fewer steps. In ${fmtInt(CHK.trials)} seeded proofs the judge caught ${fmtInt(sm.caughtDebate)} of the ${fmtInt(sm.bad)} wrong-step proofs with debate and ${fmtInt(sm.caughtDirect)} without. Our arithmetic.</p>`,
    ],
    callout: { kind: 'tip', text: 'Debate lets a strong model do the finding while a weak judge does the checking.' },
    changes: [['+', 'a critic that names a step'], ['~', 'the judge checks one step, not several']], metrics: chips('debate', 'a checkable claim', `toy ${pct(ex.debate)}`),
    scene: () => tableCard('Toy: two judges', cols3('judge', 'exact', 'seeded'), [
      ['direct, steps at random', f3(ex.direct), f3(sm.direct)],
      ['debate, critic names one', f3(ex.debate), f3(sm.debate)],
    ], 'point, then check', 1),
  },
  {
    short: 'Debate loses', chapter: 'concept', title: 'When the critic is weak, debate loses',
    body: [
      `<p>The toy has a dial: the critic's skill. At skill ${byQ[0].q}, the critic names a step at random, and the judge checks one step instead of ${CHK.m}. That is worse than the direct judge. ${FORMULA.breakEven} gives ${f3(ex.breakEven)} here. Below that, debate loses; above it, debate wins. Our arithmetic.</p>`,
      `<p>The bars show it. Even at the best critic skill the toy tops out at ${f3(byQ[byQ.length - 1].debate)}, because the ${pct(ex.jointShare, 1)} of all proofs whose flaw is only in how the steps fit together have no wrong step to name.</p>`,
      `<p>Our reading: two limits come with the method. The critic must find the flaw, and the flaw must be something the judge can verify. A strong model that can find nothing, or finds things the judge cannot check, adds no oversight.</p>`,
    ],
    callout: { kind: 'warn', text: 'A debate is only as good as its critic and as what the judge can check.' },
    changes: [['~', 'critic skill: from none to perfect']], metrics: chips('a skill dial', 'a critic that can find', `break-even ${f2(ex.breakEven)}`),
    scene: () => barsCard('Toy: accuracy by critic skill', [
      { label: 'direct judge', v: ex.direct, text: f3(ex.direct), color: COL.own },
      ...byQ.map((r) => ({ label: `skill ${r.q}`, v: r.debate, text: f3(r.debate), color: r.q < ex.breakEven ? COL.changed : r.q === CHK.q ? COL.hit : COL.mixed })),
    ], 'skill decides'),
  },
  {
    short: 'Debate results', chapter: 'concept', title: 'What the debate papers measured',
    body: [
      `<p>Irving et al. ran a first test with images: two agents compete to convince a judge that sees only a few pixels of a digit. Setup: a sparse classifier on MNIST (handwritten digits). Their result: ${qt('irvMnist')}. This is a small image task, not language.</p>`,
      `<p>Khan et al. tested debate with language models and with people. Setup: reading questions on the QuALITY task (short stories). They describe the roles this way: ${qt('khanSetting')}. Result for model judges and human judges: ${qt('khanResult')}. The same sentence says ${qt('khanWho')}. Training the debaters to be more persuasive also helped: ${qt('khanPersuade')}.</p>`,
      `<p>These are results on these tasks. Our reading: the setups are close to our toy, where the judge lacks the information and can check a quoted piece of it.</p>`,
    ],
    callout: { kind: 'tip', text: 'The gains were large, but on a small image task and on short stories. Check what the task was before you carry a number over.' },
    changes: [['+', 'an image test (a sparse classifier)'], ['+', 'a language test (QuALITY)']], metrics: chips('two tests', 'a judge lacking facts', `${PAPER.khanHuman[0]}% to ${PAPER.khanHuman[1]}%`),
    scene: () => tableCard('Reported accuracy with debate', cols3('setup', 'before', 'with debate'), [
      ['digits, six pixels', ...up(PAPER.irvingSix)],
      ['digits, four pixels', ...up(PAPER.irvingFour)],
      ['QuALITY, model judge', ...up(PAPER.khanModel)],
      ['QuALITY, person judge', ...up(PAPER.khanHuman)],
    ], 'debate helped the judge', 3),
  },
  {
    short: 'Where it breaks', chapter: 'concept', title: 'What debate still has to assume',
    body: [
      `<p>Khan et al. list their own limits. The first: ${qt('khanEvidence')}. Without that, ${qt('khanNarrative')}. Their debaters had a tool that quotes the story and checks the quote.</p>`,
      `<p>Second: ${qt('khanInfo')}, so the judge was weak only because it lacked the story, not because it could not follow the reasoning. Third: ${qt('khanDeceptive')}.</p>`,
      `<p>Our toy shows a fourth limit in numbers: a flaw that lives in how the steps fit together gives the critic nothing to point at. Our reading: debate works best where claims can be tied to evidence the judge can verify, and worst where the model's knowledge cannot be quoted. Lesson 8.24 covers a nearby method that uses written rules and AI judges.</p>`,
    ],
    callout: { kind: 'warn', text: 'Debate needs evidence the judge can verify, a critic that can find flaws, and an honest enough model.' },
    changes: [['-', 'debate without checkable evidence']], metrics: chips('limits', 'verified evidence', 'what cannot be quoted'),
    scene: () => textCard('What debate needs', [
      'evidence the judge can verify',
      'a critic that can find the flaw',
      'a flaw that sits in one claim',
      'models that are not hiding things',
    ], 'checkable evidence'),
  },
  {
    short: 'Weak teacher', chapter: 'concept', title: 'Weak-to-strong: a weak teacher, a strong student',
    body: [
      `<p>The second idea comes at the problem from the other side. The OpenAI authors ask: ${qt('wsAnalogy')} A strong model, trained further on labels from a weaker one, might do better than its teacher. Weak-to-strong generalization is that gain.</p>`,
      `<p>They measure it with the <b>performance gap recovered</b> (${raw(CMD.pgr)}): ${qt('wsPgr')} Our formula for it: ${FORMULA.pgr}. Three models are needed: the weak supervisor, the strong student trained on the weak labels, and the strong ceiling trained on true labels.</p>`,
      `<p>Our second toy: a number x between zero and one, and the true label is one when x is at least ${f2(W2S.cut)}. The weak supervisor labels ${fmtInt(W2S.n)} training points but flips each label with chance ${f2(W2S.noise)}, independently. The strong student is a threshold learner: it can only draw one cut. On ${fmtInt(W2S.test)} fresh points the weak labeler is right ${f3(nz.weakAcc)} of the time and the student ${f3(nz.student.threshold)}; the ceiling is ${f3(nz.ceiling.threshold)}. ${EXPR.pgr}. Our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'Zero means the student only copied its teacher. One means it matches a student trained on the truth.' },
    changes: [['+', 'a weak supervisor'], ['+', 'a strong student and a ceiling']], metrics: chips('PGR', 'three trained models', `toy ${f2(nz.pgr.threshold)}`),
    scene: () => tableCard('Toy: scattered mistakes', cols3('model', 'accuracy', ''), [
      ['weak supervisor', f3(nz.weakAcc), ''],
      ['student on weak labels', f3(nz.student.threshold), ''],
      ['ceiling, true labels', f3(nz.ceiling.threshold), ''],
      ['gap recovered', f2(nz.pgr.threshold), ''],
    ], 'student beats teacher', 3),
  },
  {
    short: 'Copy or learn', chapter: 'concept', title: 'The same teacher can be copied or outgrown',
    body: [
      `<p>Our toy has two weak teachers and two students. Teacher one makes scattered mistakes. Teacher two has a blind spot: it is always wrong on the band from ${f2(W2S.bandLo)} up to ${f2(W2S.bandHi)}. The students: the threshold learner from before, and a copier, which gives each test point the label of its nearest training point.</p>`,
      `<p>With scattered mistakes the threshold student recovers ${f2(nz.pgr.threshold)} of the gap. The copier gets ${f2(nz.pgr.copier)}: it learned the noise too, and it does worse than its teacher. With the blind spot, the threshold student cannot escape: the labels are consistently wrong in one band, so its best cut moves to ${f2(bl.cutWeak)} and it scores ${f2(bl.pgr.threshold)}. The copier scores ${f2(bl.pgr.copier)}. Our arithmetic, on a toy.</p>`,
      `<p>Our reading: a student helps only when its own simple preference disagrees with the teacher's mistakes. Scattered mistakes wash out. Mistakes the teacher always makes in the same place get copied. The OpenAI paper names the same worry about real models: ${qt('wsImitate')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Scattered errors can wash out. Systematic errors get copied.' },
    changes: [['+', 'scattered mistakes'], ['+', 'a blind spot'], ['~', 'student: threshold or copier']], metrics: chips('copy or learn', 'the kind of mistake', `blind spot ${f2(bl.pgr.threshold)}`),
    scene: () => tableCard('Toy: gap recovered', cols3('teacher', STUDENTS[0], STUDENTS[1]), [
      ['scattered mistakes', f2(nz.pgr.threshold), f2(nz.pgr.copier)],
      ['a blind spot', f2(bl.pgr.threshold), f2(bl.pgr.copier)],
    ], 'the mistake decides', 0),
  },
  {
    short: 'Paper results', chapter: 'concept', title: 'What the weak-to-strong paper found',
    body: [
      `<p>Setup first. The paper uses models in the GPT-4 family: GPT-4 as the strong student, a GPT-2-level model as the weak supervisor, on a set of language tasks, plus chess puzzles and a reward-modeling task (the same kind of model as lesson 8.9). Findings: ${qt('wsHalf')}. Naive training is not enough: ${qt('wsNaive')}. And ${qt('wsRm')}</p>`,
      `<p>The paper tried three fixes. One adds an auxiliary loss (an extra training penalty) that encourages the student to make confident predictions. On the language tasks, with it, ${qt('wsEighty')}. That is the typical figure, not a promise: in the paper's detailed results the loss does not always help, for example when the gap between the weak supervisor and the strong student is small.</p>`,
      `<p>The authors are plain about the limit: ${qt('wsProof')}. They list why their setup may flatter the results: ${qt('wsDisImit')}, and ${qt('wsLatent')}. Our reading: this is proof that the idea is not empty, not a method to switch on for a real superhuman model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Real gains on language tasks, weak gains on reward modeling, and the authors call the methods proofs of concept.' },
    changes: [['+', 'a confidence loss'], ['~', 'naive finetuning is not enough']], metrics: chips('GPT-4 student', 'a gap to recover', `nearly ${PAPER.wsConfidence}% on NLP`),
    scene: () => textCard('Reported: weak-to-strong', [
      'student: GPT-4, supervisor: GPT-2-level',
      'plain finetuning: about half the gap',
      `with a confidence loss: nearly ${PAPER.wsConfidence}%`,
      'reward modeling: particularly poor',
    ], 'gains, with limits'),
  },
  {
    short: 'Take away', chapter: 'result', title: 'What to take away, and what we did not show',
    body: [
      `<p>Both methods turn a hard job (judging work you cannot do) into an easier one. Debate asks the judge to check one pointed-at claim. Weak-to-strong asks the student to learn what the teacher was reaching for and not what the teacher said. Each fails where its assumption fails: debate needs evidence the judge can verify and a critic that can find flaws, and weak-to-strong needs mistakes that are not systematic.</p>`,
      `<p>What we could not show: any run on a real model. Our two toys are made-up settings with a seeded random-number generator, and the checked claims about real models come from the four saved papers. We did not check the complexity-theory argument, how the tasks in those papers were built beyond what the papers say, or whether any of this holds for a model that is hiding something.</p>`,
      `<p>Next: how to test an assistant on helpful, harmless and honest together (lesson 8.26). How a model games a weak reward is in lesson 8.15.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep some answers that no judge touched, and measure against them.' },
    changes: [['+', 'four checks for oversight']], metrics: chips('keep a held-out set', 'answers no judge saw', 'copied mistakes'),
    scene: () => textCard('When labels may be weak', [
      'test the judge on known flaws',
      'point at one claim, then check it',
      'compute the gap recovered',
      'keep some answers no judge touched',
    ], 'check the judge'),
  },
];

export const lesson = {
  id: 't8-oversight-beyond-human', number: '8.25', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Oversight beyond human labels',
  summary: 'What scalable oversight is, why checking is cheaper than finding, how debate and weak-to-strong training try to use that, what the published tests show, and two small toys that show when each helps and when it does not.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.26 Evaluating an assistant', nextHref: '#/8.26/1',
  metrics: [{ key: 'idea', label: 'Idea' }, { key: 'needs', label: 'Needs' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Why labels need a judge who can tell', step: 1 },
    { text: 'Why checking beats finding, and how debate uses it', step: 4 },
    { text: 'What the debate papers measured and assumed', step: 7 },
    { text: 'Weak-to-strong: when a student outgrows its teacher', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-oversight-beyond-human.py', import.meta.url), 'Runs both toys: a proof where a judge checks a few steps against a critic who names one, and a weak teacher labelling points for two students. Change the critic skill, the noise or the blind band and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-oversight-beyond-human/math.js'),
  },
};
