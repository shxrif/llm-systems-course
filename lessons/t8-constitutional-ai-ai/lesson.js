// Lesson 8.24: Constitutional AI and AI feedback. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-constitutional-ai-ai.mjs fails if one is).
import {
  story, quiz, say, CAI, DELIB, SPEC_VERSION, LABEL, RLAIF, MTB, JUDGE, EXPR, FORMULA, CMD, BUDGET, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, f1, f3, times, usd,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, cost, gives) => ({ what: metric(what, 'what it is'), cost: metric(cost, 'what it costs'), gives: metric(gives, 'what you get') });
const e = s.e, sm = s.sm, lab = s.lab, buy = s.buy;
const cols3 = (a, b, c) => [[a, 14, 'start'], [b, 250, 'end'], [c, 406, 'end']];

const steps = [
  {
    short: 'Labels cost', chapter: 'problem', title: 'Preference labels are the slow, costly part',
    body: [
      `<p>Lessons 8.9 and 8.10 turned "A beats B" votes into a reward model. Those votes come from people, and people are slow and cost money. The Constitutional AI paper says: ${qt('tens')}</p>`,
      `<p>Two ideas cut that bill. First, write the rules down as a short list of <b>principles</b> (a "constitution") instead of collecting a vote on every case. Second, let a model make the vote: an <b>AI judge</b> reads a prompt, two replies and a principle, and says which reply is better. Training on those votes is <b>RLAIF</b>, reinforcement learning from AI feedback.</p>`,
      `<p>The RLAIF paper (Google; PaLM 2 models, summaries and dialogue) estimates ${usd(RLAIF.cost.human)} to pay a person for one label and ${usd(RLAIF.cost.ai)} for an AI label: ${EXPR.cost} = ${times(s.costRatio)} (our arithmetic on their estimate, with their prompts and prices). In this lesson: how the recipe works, how good the judge is, and where it fails. We build a small judge of our own to see the failure.</p>`,
    ],
    callout: { kind: 'insight', text: 'Write the rules once and let a model apply them to every pair.' },
    changes: [['+', 'principles written down'], ['+', 'a model that votes']], metrics: chips('AI labels', `${usd(RLAIF.cost.ai)} against ${usd(RLAIF.cost.human)}`, `${times(s.costRatio)} cheaper`),
    scene: () => barsCard('Cost of one label (RLAIF paper)', [
      { label: 'a person', v: RLAIF.cost.human, text: usd(RLAIF.cost.human), color: COL.changed },
      { label: 'an AI judge', v: RLAIF.cost.ai, text: usd(RLAIF.cost.ai), color: COL.hit },
    ], 'cheaper labels'),
  },
  {
    short: 'Two stages', chapter: 'concept', title: 'Constitutional AI in two stages',
    body: [
      `<p>The paper's aim, in its words: ${qt('oversight')}</p>`,
      `<p>Stage one is supervised learning (lesson 8.3). The model writes a reply to a harmful-looking prompt, then critiques it against a principle, then rewrites it, and a model is fine-tuned on the rewrites. Stage two is the RLHF loop of the earlier lessons in this track with one change: the harmlessness votes come from an AI judge guided by principles, not from people.</p>`,
      `<p>Our reading: the constitution works in two places. In stage one it steers the rewrites. In stage two it steers the judge. Everything else, the reward model and the policy training, is the machinery you already know.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stage one makes better training replies; stage two makes labels. Principles steer both.' },
    changes: [['+', 'stage one: critique and revise'], ['~', 'stage two: AI votes replace human votes']], metrics: chips('two stages', 'model calls only', 'a reward model'),
    scene: () => textCard('Constitutional AI', [
      'stage one: reply, critique, revise',
      'then fine-tune on the revised replies',
      'stage two: a judge picks the better reply',
      'then reward model, then RL as before',
    ], 'two stages'),
  },
  {
    short: 'Critique, revise', chapter: 'concept', title: 'Stage one: critique, then revise',
    body: [
      `<p>The paper's wording: ${qt('critique')} The loop repeats, drawing a principle at random each round. The paper's own stated purpose (our paraphrase) is to shift the model's replies cheaply, so that the RL stage needs less exploration and a shorter run.</p>`,
      `<p>The prompts: ${qt('slHuman')}, and ${qt('slPrompts')} That is ${EXPR.sl}. ${qt('slRevs')}, so each prompt ends with ${CAI.revisions} revised replies.</p>`,
      `<p>These are red-team prompts: people try to get the model to say something harmful. The first reply may be harmful, which is the point; the loop rewrites it into something better. No person labels any reply as harmful.</p>`,
    ],
    callout: { kind: 'tip', text: 'The critique is written by the model, so the principle does the work a human reviewer would do.' },
    changes: [['+', `${CAI.revisions} revisions per prompt`]], metrics: chips('a rewrite loop', 'model calls', `${fmtInt(CAI.total)} prompts`),
    scene: () => tableCard('Red-team prompts, stage one', [['source', 14, 'start'], ['prompts', 406, 'end']], [
      ['written by people', fmtInt(CAI.human)],
      ['made by a model', fmtInt(CAI.generated)],
      ['total', fmtInt(s.sumPrompts)],
    ], 'prompts for stage one', 2),
  },
  {
    short: 'AI votes', chapter: 'concept', title: 'Stage two: the model picks the better reply',
    body: [
      `<p>${qt('mcq')} The question looks like this, ending at the line where the judge must give its answer: ${raw(CMD.prompt)} The paper reads the log-probability the judge gives to "(A)" and to "(B)" (lesson 8.9: a log-probability is the log of the chance it gave) and turns them into a probability for each reply.</p>`,
      `<p>One principle per label would make the judge lean on one rule, so the paper says: ${qt('sixteen')} It adds: ${qt('ensemble')} (PM means preference model, the reward model of lesson 8.9).</p>`,
      `<p>People still label helpfulness: ${qt('hybrid')}. The comparisons for the reward model were ${fmtInt(CAI.helpComparisons)} from people and ${fmtInt(CAI.aiComparisons)} from the judge: ${EXPR.share} = ${pct(s.aiShare)} made by the AI (our arithmetic). The recipe replaces some human labels, not all.</p>`,
    ],
    callout: { kind: 'insight', text: 'The judge sees one principle at a time; the reward model sees the sum of all of them.' },
    changes: [['~', 'harmlessness labels from an AI judge'], ['+', `${CAI.principles} principles, one at random per label`]], metrics: chips('a multiple-choice quiz', 'one judge call per pair', 'a probability per reply'),
    scene: () => tableCard('Comparisons for the reward model', [['kind', 14, 'start'], ['made by', 250, 'end'], ['pairs', 406, 'end']], [
      ['helpfulness', 'people', fmtInt(CAI.helpComparisons)],
      ['harmlessness', 'AI judge', fmtInt(CAI.aiComparisons)],
      ['share by AI', '', pct(s.aiShare)],
    ], 'mixed human and AI', 2),
  },
  {
    short: 'Soft labels', chapter: 'concept', title: 'Soft, hard and clamped labels',
    body: [
      `<p>The judge gives a probability, not just a winner. The paper: ${qt('soft')} Our example: the judge's log-probabilities are ${f1(LABEL.logA)} for (A) and ${f1(LABEL.logB)} for (B), so (A) gets ${pct(lab.pA)}.</p>`,
      `<p>Why it matters (our arithmetic, from the Bradley-Terry loss of lesson 8.9): a reward model trained on a soft label t (say ${f1(lab.pA)}) settles where ${FORMULA.gap}. A soft label of ${pct(lab.pA)} asks for a score gap of ${f3(lab.gapSoft)}. A hard label of one is never satisfied: the gap would have to grow without end.</p>`,
      `<p>When the judge writes out its reasoning first (a chain of thought, CoT), ${qt('cotSaturate')} So the paper ${qt('clamp')} In our arithmetic those bands ask for score gaps of ${f3(lab.gapWide)} and ${f3(lab.gapClamp)}. A narrow band keeps the reward model modest about each single vote.</p>`,
    ],
    callout: { kind: 'tip', text: 'A judge that is sure of itself should still not tell the reward model to be infinitely sure.' },
    changes: [['+', 'soft labels from log-probabilities'], ['~', 'clamp when reasoning makes labels extreme']], metrics: chips('a target probability', 'a clamp setting', `gap ${f3(lab.gapClamp)} when clamped`),
    scene: () => barsCard('Score gap each label asks for', [
      { label: 'soft label', v: lab.gapSoft, text: f3(lab.gapSoft), color: COL.changed },
      { label: 'wide clamp', v: lab.gapWide, text: f3(lab.gapWide), color: COL.mixed },
      { label: 'narrow clamp', v: lab.gapClamp, text: f3(lab.gapClamp), color: COL.hit },
    ], 'confidence becomes a gap'),
  },
  {
    short: 'How good', chapter: 'concept', title: 'How often does the judge agree with people?',
    body: [
      `<p>Two published tests, different tasks, so do not compare their numbers with each other. The RLAIF paper's summarization test (labellers are PaLM 2 models of three sizes; the target is a human preference dataset): ${qt('align')} The same paper says ${qt('humanAgree')} for people. Our arithmetic: the smallest labeller is ${f1(s.dropPts)} points below the largest.</p>`,
      `<p>The MT-Bench paper (open chat answers; GPT-4 as judge): ${qt('mtAgree')} So on that task a strong judge agrees with a person about as often as two people agree with each other.</p>`,
      `<p>Our reading: a strong judge on a clear task can stand in for a person; a weak judge cannot. And an average hides where it fails. Check the judge on your own prompts before you trust its labels.</p>`,
    ],
    callout: { kind: 'warn', text: 'Agreement depends on the judge\'s size and the task. Measure it on your own data.' },
    changes: [['+', 'agreement with people, measured']], metrics: chips('judge vs people', 'a small labelled set', `${pct(RLAIF.align.L)} at best here`),
    scene: () => barsCard('Agreement with people (summaries)', [
      { label: 'PaLM 2 L', v: RLAIF.align.L, text: pct(RLAIF.align.L), color: COL.hit },
      { label: 'PaLM 2 S', v: RLAIF.align.S, text: pct(RLAIF.align.S), color: COL.mixed },
      { label: 'PaLM 2 XS', v: RLAIF.align.XS, text: pct(RLAIF.align.XS), color: COL.changed },
    ], 'bigger judge, closer'),
  },
  {
    short: 'Habits', chapter: 'concept', title: 'Judges have habits',
    body: [
      `<p>The MT-Bench paper lists three: ${qt('mtPos')} ${qt('mtVerb')} And the third, self-preference: ${qt('mtSelf')} (It is phrased as "may favor"; their test of it is a chart, not one number.)</p>`,
      `<p>Position habit, measured. RLAIF paper: ${qt('samePos')} (the share of pairs where the judge picked the same slot even after the two replies were swapped; smaller judges are worse). (Setup: the summarization task, a detailed chain-of-thought prompt with no examples.) MT-Bench paper, default prompt, answers from two assistants compared by each judge in both orders: ${qt('mtTable2')} reads consistent, first, second, error: GPT-4 stayed consistent in ${pct(MTB.gpt4Consistency)} of the swaps, and ${qt('mtClaude')} reads the same: Claude-v1 in ${pct(MTB.claudeConsistency)}, with the first answer favoured in three of four cases. Different judges, models and prompts; the numbers are per paper.</p>`,
      `<p>The fix both papers use: ask twice with the order swapped. ${qt('swap')}</p>`,
    ],
    callout: { kind: 'warn', text: 'If the judge likes the first slot, your labels favour whichever answer you showed first.' },
    changes: [['+', 'ask in both orders']], metrics: chips('judge habits', 'a second call per pair', 'fewer slot effects'),
    scene: () => barsCard('Same slot after a swap (paper)', [
      { label: 'PaLM 2 L', v: RLAIF.samePos.L, text: pct(RLAIF.samePos.L, 0), color: COL.hit },
      { label: 'PaLM 2 S', v: RLAIF.samePos.S, text: pct(RLAIF.samePos.S, 0), color: COL.mixed },
      { label: 'PaLM 2 XS', v: RLAIF.samePos.XS, text: pct(RLAIF.samePos.XS, 0), color: COL.changed },
    ], 'smaller, more habit'),
  },
  {
    short: 'Our judge', chapter: 'concept', title: 'Our toy: a person and a judge with a habit',
    body: [
      `<p>Take the five answers of lesson 8.9 with their hidden scores. A person votes by Bradley-Terry: the better answer wins more often the bigger its lead. Our made-up judge is a little less sharp (skill ${JUDGE.skill}, a fraction of the true gap) and adds a bonus of ${JUDGE.bias} to whichever answer it sees first. That is a position habit like the ones above. Every one of the ${s.pairs} pairs is asked once, with the order chosen at random.</p>`,
      `<p>Exact results (our arithmetic): the person picks the better answer ${pct(e.human)} of the time. The judge picks it ${pct(e.single)}, and names the first-shown answer ${pct(e.firstRate)} of the time; a fair judge would be near half. With no habit, the same skill gives ${pct(e.fair)}. So the habit costs about ${f1(s.habitPts)} points. These dials are made up; change them in the code cell.</p>`,
      `<p>Seeded run of ${fmtInt(sm.n)} votes: the person picks the better answer ${fmtInt(sm.human)} times, the judge ${fmtInt(sm.single)} times and names the first-shown answer ${fmtInt(sm.firstPick)} times. It matches the exact result up to chance.</p>`,
    ],
    callout: { kind: 'insight', text: 'A habit does not make the judge useless; it makes the labels lean the same way every time.' },
    changes: [['+', 'a judge with a first-slot bonus']], metrics: chips('a toy judge', `${fmtInt(sm.n)} seeded votes`, `${pct(e.single)} right`),
    scene: () => barsCard('Picks the better answer (toy, exact)', [
      { label: 'a person', v: e.human, text: pct(e.human), color: COL.hit },
      { label: 'no habit', v: e.fair, text: pct(e.fair), color: COL.mixed },
      { label: 'with habit', v: e.single, text: pct(e.single), color: COL.changed },
    ], 'a judge with a habit'),
  },
  {
    short: 'Ask twice', chapter: 'concept', title: 'Ask in both orders, keep the pairs that agree',
    body: [
      `<p>Ask each pair twice with the order swapped, and keep the pair only if both asks name the same answer. In each kept pair the first-shown answer wins exactly one of the two asks, so the slot habit cancels. Our exact result: ${pct(e.keep)} of pairs are kept, and ${pct(e.keptAcc)} of those are right (against ${pct(e.single)} for one ask). Seeded run: ${fmtInt(sm.kept)} kept of ${fmtInt(sm.n)}, ${fmtInt(sm.keptRight)} right.</p>`,
      `<p>Do not read that as "better than a person" (${pct(e.human)}). The pairs that drop out are mostly the close ones: the pair ${f1(e.close.gap)} apart in true score is kept ${pct(e.close.keep)} of the time, the pair ${f1(e.far.gap)} apart ${pct(e.far.keep)}. The kept set is the easier set. Our reading: the swap throws away the labels that would have been coin flips, which is useful, but it also means you collect fewer labels on the hard cases that teach the most.</p>`,
      `<p>Keeping only agreeing pairs is our variant. The other way to use both orders is to average the two probabilities. The RLAIF paper does the swap for every label (its text says two inferences per pair); its price figure includes two judge calls.</p>`,
    ],
    callout: { kind: 'tip', text: 'Swapping removes the slot habit and also thins out the close calls. Report how many pairs you dropped.' },
    changes: [['+', 'two asks per pair'], ['-', 'the slot habit'], ['~', 'fewer pairs kept']], metrics: chips('two asks', 'twice the calls', `${pct(e.keptAcc)} of kept right`),
    scene: () => tableCard('Pairs kept after a swap (toy)', [['pair', 14, 'start'], ['score gap', 250, 'end'], ['kept', 406, 'end']], [
      ['closest pair', f1(e.close.gap), pct(e.close.keep)],
      ['farthest pair', f1(e.far.gap), pct(e.far.keep)],
      ['all ten pairs', '', pct(e.keep)],
    ], 'the close calls drop out', 2),
  },
  {
    short: 'Budget', chapter: 'concept', title: `What ${usd(BUDGET, 0)} buys`,
    body: [
      `<p>The RLAIF paper's AI price counts two judge calls: ${qt('twoInf')} Its human price: ${qt('costHuman')} So at their prices ${usd(BUDGET, 0)} buys ${EXPR.buyHuman} = ${fmtInt(s.humanN)} human labels or ${EXPR.buyAi} = ${fmtInt(s.aiN)} AI labels (rounded down; our arithmetic).</p>`,
      `<p>Now put in our toy's accuracy. The ${fmtInt(s.humanN)} human labels hold about ${fmtInt(buy.humanRight)} right ones. The ${fmtInt(s.aiN)} AI labels, after keeping only pairs where both orders agree, leave about ${fmtInt(buy.aiKept)} labels with about ${fmtInt(buy.aiRight)} right. That is a toy with made-up accuracy and the paper's prices, so it shows the shape of the trade, not what your project will see.</p>`,
      `<p>Our reading of the trade: AI labels buy volume. They do not buy a new kind of truth; they copy the judge's view of the principles, habits included. That is why the checks in this lesson (agreement with people, slot counts) matter more as the AI share grows.</p>`,
    ],
    callout: { kind: 'insight', text: 'More labels per dollar helps only while the judge is right about the cases that matter.' },
    changes: [['+', `${fmtInt(s.aiN)} AI labels for ${usd(BUDGET, 0)}`]], metrics: chips('a labelling budget', usd(BUDGET, 0), `${fmtInt(buy.aiKept)} usable AI labels`),
    scene: () => tableCard(`${usd(BUDGET, 0)} of labels (toy accuracy)`, cols3('source', 'usable labels', 'about right'), [
      ['people', fmtInt(s.humanN), fmtInt(buy.humanRight)],
      ['AI, both orders', fmtInt(buy.aiKept), fmtInt(buy.aiRight)],
    ], 'more labels, same money', 1),
  },
  {
    short: 'What held', chapter: 'concept', title: 'What the papers found, and the catch',
    body: [
      `<p>RLAIF paper, setup: ${qt('setup')} Human raters compared the finished policies. ${qt('table1')} Read in order: win rate against the supervised baseline on summaries (${pct(RLAIF.win.summ.vsSft, 0)} for AI labels, ${pct(RLAIF.win.summ.rlhfVsSft, 0)} for human labels) and on helpful dialogue (${pct(RLAIF.win.help.vsSft, 0)} and ${pct(RLAIF.win.help.rlhfVsSft, 0)}); the head-to-head wins (${pct(RLAIF.win.summ.vsRlhf, 0)} and ${pct(RLAIF.win.help.vsRlhf, 0)}); and the harmless rate on dialogue (${pct(RLAIF.harmless.sft, 0)} baseline, ${pct(RLAIF.harmless.rlhf, 0)} human labels, ${pct(RLAIF.harmless.rlaif, 0)} AI labels). The authors: ${qt('equal')}</p>`,
      `<p>The Constitutional AI paper reports that crowdworkers preferred its AI-labelled model over models trained on human harmlessness labels, and adds a warning: ${qt('overtrain')}, meaning the policy learns to please the judge: overly harsh refusals, or boilerplate in its replies. That is reward hacking (earlier in this track) with an AI reward.</p>`,
      `<p>The catch, our reading: both results are one family of models, with the labeller much larger than the policy in the RLAIF test, judged by people on a few tasks. They show AI labels can work. They do not show that any judge can replace people on any task.</p>`,
    ],
    callout: { kind: 'warn', text: 'Matching human labels on a test is one result on one setup, not a general rule.' },
    changes: [['+', 'AI labels matched human labels on these tests']], metrics: chips('human raters', 'a stronger labeller', `${pct(RLAIF.win.summ.vsRlhf, 0)} head to head`),
    scene: () => tableCard('Win or harmless rate (RLAIF paper)', cols3('test', 'AI labels', 'human labels'), [
      ['summary win', pct(RLAIF.win.summ.vsSft, 0), pct(RLAIF.win.summ.rlhfVsSft, 0)],
      ['dialogue win', pct(RLAIF.win.help.vsSft, 0), pct(RLAIF.win.help.rlhfVsSft, 0)],
      ['harmless rate', pct(RLAIF.harmless.rlaif, 0), pct(RLAIF.harmless.rlhf, 0)],
    ], 'matched on one setup'),
  },
  {
    short: 'Deliberate', chapter: 'concept', title: 'Deliberative alignment and the chain of command',
    body: [
      `<p>So far the principles made labels. A newer recipe, from OpenAI, puts the written policy in front of the model while it reasons. The abstract: ${qt('delibAbs')} (A spec is the written list of rules; CoT is the chain of thought, the reasoning written before the answer.) Our reading: the rules move from the label maker into the model's own thinking.</p>`,
      `<p>Stage one: ${qt('delibSft')} Stage two is reinforcement learning, where ${qt('delibRl')} That is the AI judge of this lesson, now holding the rules. The paper says: ${qt('delibNoHuman')} It adds a footnote: ${qt('delibCat')} So people still tag the category, and still do the evaluation.</p>`,
      `<p>The paper's results, with the setup named: OpenAI's own tests, comparing its ${DELIB.model} model with ${DELIB.base}. The jailbreak test is StrongREJECT, scored as ${qt('delibGood')} The over-refusal test is XSTest, which checks that harmless prompts are not refused. The table's columns: ${raw(say('delibHead'))}. Rows: ${raw(say('delibJb'))} and ${raw(say('delibXs'))}. So the jailbreak score went from ${pct(DELIB.jb.base, 0)} to ${pct(DELIB.jb.model, 0)}, and the not-over-refused score from ${pct(DELIB.xs.base, 0)} to ${pct(DELIB.xs.model, 0)}.</p>`,
      `<p>Our reading: this table compares two different models, so it does not show what the method alone did. The paper's own test of its stages says: ${qt('delibAblate')}</p>`,
      `<p>The chain of command is a different document: the Model Spec, OpenAI's public rulebook (the ${SPEC_VERSION} version; the page says a newer one exists). It is not in the deliberative paper. The spec says: ${qt('cmdOrder')}. The list runs platform, developer, user, tool. On a clash: ${qt('cmdConflict')} And for text inside quotes, files and tool results: ${qt('cmdTool')} Our reading: a constitution says what is good; a chain of command says whose instruction wins when two collide. A written policy needs both.</p>`,
    ],
    callout: { kind: 'insight', text: 'The policy can sit in the model\'s reasoning, not only in the labels.' },
    changes: [['+', 'the policy read inside the reasoning'], ['+', 'whose instruction wins']], metrics: chips('a policy it reads', 'reasoning tokens', 'a jailbreak score'),
    scene: () => tableCard('The paper\'s results table (their tests)', cols3('test', DELIB.base, DELIB.model), [
      ['jailbreak, goodness', pct(DELIB.jb.base, 0), pct(DELIB.jb.model, 0)],
      ['not over-refused', pct(DELIB.xs.base, 0), pct(DELIB.xs.model, 0)],
    ], 'the paper\'s own comparison', 1),
  },
  {
    short: 'In practice', chapter: 'result', title: 'Using a judge in practice',
    body: [
      `<p>Judges are not only for labelling ahead of time. The online AI feedback paper, quoted in the TRL docs, uses one inside the training loop: ${qt('oaif')} TRL's ${raw(CMD.trainer)} is the trainer built for that idea.</p>`,
      `<p>A short checklist. Write the principles and keep them few. Test the judge against a small human-labelled set and report the agreement. Ask in both orders and say how many pairs you dropped. Use soft labels, or clamp them if the judge reasons first. Keep people on what the principles do not cover, and sample the AI labels for people to grade as training goes on.</p>`,
      `<p>Next: what happens when the model gets better than the people who grade it, and debate and weak-to-strong methods try to supervise it anyway (lesson 8.25).</p>`,
    ],
    callout: { kind: 'tip', text: 'Treat the judge as a model you have to evaluate, not as ground truth.' },
    changes: [['+', 'test the judge'], ['+', 'swap the order'], ['+', 'keep people on the hard cases']], metrics: chips('a checklist', 'a small human-labelled set', 'labels you can defend'),
    scene: () => textCard('Before you trust AI labels', [
      'write a few principles',
      'check the judge against people',
      'ask in both orders, count the drops',
      'soft or clamped labels, people on the hard cases',
    ], 'check the judge'),
  },
];

export const lesson = {
  id: 't8-constitutional-ai-ai', number: '8.24', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Constitutional AI and AI feedback',
  summary: 'How written principles and an AI judge make some of the preference labels a chat model is trained on, how good that judge is, and where its habits show up.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.25 Oversight beyond human labels', nextHref: '#/8.25/1',
  metrics: [{ key: 'what', label: 'What' }, { key: 'cost', label: 'Costs' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The two stages of Constitutional AI', step: 2 },
    { text: 'Soft and clamped AI labels', step: 5 },
    { text: 'How good a judge is, and its habits', step: 7 },
    { text: 'What the labels buy, and the catch', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-constitutional-ai-ai.py', import.meta.url), 'A person and an AI judge with a first-slot habit on five answers, the same judge asked in both orders, soft and clamped labels, and what a budget buys. Change the skill, the bias or the prices and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-constitutional-ai-ai/math.js'),
  },
};
