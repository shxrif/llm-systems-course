// Lesson 8.19: GRPO and verifiable rewards. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-grpo-verifiable-rewards.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, PROMPT, REPLY_NAMES,
  SOURCES, CHECKED, WORK, DEEPER, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const chips = (term, number, watch) => ({ term: metric(term, 'the idea'), number: metric(number, 'the number'), watch: metric(watch, 'what to watch') });
const [raw, mean, grpo] = s.byMode;
const PASSR = Math.max(...s.grp.R), FAILR = Math.min(...s.grp.R);
const names = ['worst', 'low', 'high', 'best'];
const [c4, c2, c1] = s.qwen.copies;
const lr = s.byLr, G = s.byG;

const steps = [
  {
    short: 'No judge', chapter: 'problem', title: 'A reward with no reward model',
    body: [
      `<p>Lessons 8.9 to 8.13 gave the policy a reward from a <b>reward model</b>: a trained network that scores a reply (lesson 8.9). Training one, checking it and keeping it in memory all cost work. Some tasks need none of that. A maths answer is right or it is not. Code passes its tests or it does not.</p>`,
      `<p>A <b>verifiable reward</b> is a rule that checks the reply and returns a reward, with no trained model in the loop. The DeepSeek-R1 paper describes two such rules. First, for maths: ${qt('accuracy')}. Second, for code: ${qt('compiler')}. The Hugging Face course says the same about the tasks it covers: ${qt('hfVerifiable')}</p>`,
      `<p>The question of this lesson: how does a policy learn from only right or wrong? The answer is GRPO, a method from the DeepSeekMath paper, and a habit: sample a <b>group</b> of replies per prompt and compare them with each other.</p>`,
    ],
    callout: { kind: 'insight', text: 'No judge model: a rule says right or wrong. The learning comes from comparing replies within a group.' },
    changes: [['+', 'a rule as the reward'], ['-', 'the trained reward model']], metrics: chips('verifiable reward', 'right or wrong', 'the checker'),
    scene: () => textCard('Where the reward comes from', [
      'reward model: a trained network',
      'verifiable reward: a rule',
      'maths: compare the final answer',
      'code: run the tests',
    ], 'a rule, not a judge'),
  },
  {
    short: 'Checker', chapter: 'concept', title: 'Our checker, and what it cannot see',
    body: [
      `<p>Our running example is a toy, so we can read every number. The prompt is "${esc(PROMPT.text)}" and the truth is ${PROMPT.truth}. Our own checker (not a library's) does two checks. The <b>format check</b> passes if the reply has an ANSWER tag. The <b>accuracy check</b> passes if the text after the tag equals the truth, character for character. The R1 paper uses the same two kinds: ${qt('ruleBased')}</p>`,
      `<p>Five test replies, below. ${s.nRightTruly} of the ${s.verdicts.length} contain the right number, but only ${s.nCorrect} pass. One has no tag. One writes the number with a decimal point. Our reading: a strict rule turns a right idea written differently into a zero, so the policy will learn whatever writing the rule likes. The next lessons come back to this (lesson 8.20).</p>`,
      `<p>In TRL, the Hugging Face library for post-training, such a rule is a plain function. The docs: ${qt('trlFn')}</p>`,
    ],
    callout: { kind: 'warn', text: 'The checker defines what right means. Anything it cannot see, the policy cannot learn.' },
    changes: [['+', 'a format check and an accuracy check'], ['~', 'strict matching turns some right answers into zeros']], metrics: chips('checker', `${s.nCorrect} of ${s.verdicts.length} pass`, 'right idea, wrong format'),
    scene: () => tableCard('Our checker on five replies', [['reply', 14, 'start'], ['format', 270, 'end'], ['accuracy', 406, 'end']],
      REPLY_NAMES.map((nm, i) => [nm, String(s.verdicts[i].format), String(s.verdicts[i].accuracy)]), 'a rule, not a model'),
  },
  {
    short: 'Group', chapter: 'concept', title: 'A group of replies for each prompt',
    body: [
      `<p>The toy policy is one prompt with ${s.K} answer styles. Each style passes the checker with a fixed chance, worst to best: ${s.pass.map(f2).join(', ')}. A uniform start picks each style equally, so it passes ${pct(s.Q0)} of the time; always picking the best would pass ${pct(s.BEST)}. Everything is seeded and made up. Nothing here runs a language model or a GPU.</p>`,
      `<p>GRPO, <b>group relative policy optimization</b>, does not score one reply at a time. For each prompt it writes a group of ${s.G} replies. The Hugging Face course: ${qt('hfGroup')} The TRL default is ${s.trl.numGenerations} replies per prompt, and our toy uses the same. Each reply gets its reward from the checker: ${PASSR} for a pass, ${FAILR} for a fail.</p>`,
      `<p>Our first group, drawn at the uniform start, had these rewards: ${s.grp.R.join(', ')}. One reply in ${s.G} passed. Our reading: that single pass is the news of the group, and it needs a way to count for something.</p>`,
    ],
    callout: { kind: 'tip', text: 'The group is the unit of learning: the replies are compared with their own group, not with a fixed bar.' },
    changes: [['+', 'many replies per prompt'], ['+', 'a reward from the rule for each']], metrics: chips('group', `${s.G} replies`, `start pass rate ${f2(s.Q0)}`),
    scene: () => tableCard('Our toy: four answer styles', [['style', 14, 'start'], ['pass rate', 406, 'end']],
      names.map((nm, k) => [nm, f2(s.pass[k])]), 'pass rate per style'),
  },
  {
    short: 'Advantage', chapter: 'concept', title: 'The advantage comes from the group',
    body: [
      `<p>An <b>advantage</b> says how much better a reply is than the average (lesson 8.11 and 8.12). GRPO takes the average from the group itself. The DeepSeekMath paper: ${qt('normalized')} As a formula: ${FORMULA.adv}. The Hugging Face course calls it grading on a curve: ${qt('hfCurve')}</p>`,
      `<p>Our first group: mean ${f3(s.m)}, standard deviation ${f3(s.sd)} (${FORMULA.std}). A reply that passed: ${EXPR.advRight}. A reply that failed: ${EXPR.advWrong}. Without the division, the passing reply would get ${f3(s.rightRaw)} and a failing one ${f3(s.wrongRaw)}. The division makes the lone pass count for much more.</p>`,
      `<p>Our arithmetic: the advantages of a group add up to zero, because each is the reward minus the group mean. So the group never pushes everything up at once. It moves probability from the replies below average to the ones above. Because the baseline is the group, there is no value network (step six).</p>`,
    ],
    callout: { kind: 'insight', text: 'A rare success gets a big advantage; the many failures each get a small negative one.' },
    changes: [['+', 'advantage from group mean and std'], ['-', 'a trained baseline']], metrics: chips('advantage', `pass ${f2(s.rightAdv)}`, `fail ${f2(s.wrongAdv)}`),
    scene: () => tableCard('Our first group of replies', [['reply', 14, 'start'], ['reward', 150, 'end'], ['minus mean', 270, 'end'], ['advantage', 406, 'end']], [
      ['passed', String(PASSR), f2(s.rightRaw), f2(s.rightAdv)],
      ['failed', String(FAILR), f2(s.wrongRaw), f2(s.wrongAdv)],
    ], 'rare pass, big push'),
  },
  {
    short: 'Silent group', chapter: 'concept', title: 'When a group says nothing',
    body: [
      `<p>If every reply in a group gets the same reward, the group mean equals every reward, so every advantage is zero. There is nothing to compare, so that prompt teaches nothing in that round. We call it a <b>silent group</b>. It happens on prompts the model always gets right and on prompts it never gets right.</p>`,
      `<p>Our arithmetic: if one reply passes with chance q, and the group has G replies, ${FORMULA.zero}. At our uniform start q is ${f2(s.Q0)}. For G = ${s.G}: ${EXPR.zero8}, about ${pct(s.zero8, 1)}. For a group of ${G[0].G}: ${EXPR.zero2}, about ${pct(G[0].zeroStart)}. The bigger the group, the rarer the silence.</p>`,
      `<p>These are chances at the start for one prompt. On a prompt where q is near zero, even a big group stays silent most of the time, and no group size fixes a prompt the model cannot pass at all. Our reading: a run needs prompts that its policy sometimes passes and sometimes fails, or the groups say nothing.</p>`,
      `<p>Later work took this on directly. The DAPO paper (a follow-up method for large reasoning runs) says of GRPO: ${qt('dapoZero')}. Its fix: ${qt('dapoFilter')}. So it samples more prompts and keeps only groups that mix passes and fails. That is one paper's setup, on a much bigger run than our toy. Other GRPO successors are the subject of lesson 8.20a.</p>`,
    ],
    callout: { kind: 'tip', text: 'Log how many groups were silent. They cost generation time and teach nothing.' },
    changes: [['+', 'silent groups: same reward everywhere'], ['~', 'more replies per group, fewer silent groups']], metrics: chips('silent group', `${pct(s.zero8, 1)} at ${s.G}`, `${pct(s.byG[0].zeroStart)} at ${G[0].G}`),
    scene: () => barsCard('Chance of a silent group', G.map((x) => ({ label: `group of ${x.G}`, v: x.zeroStart, text: pct(x.zeroStart, 1), color: x.zeroStart > 0.1 ? COL.changed : COL.hit })), 'bigger groups, fewer silent'),
  },
  {
    short: 'No critic', chapter: 'concept', title: 'No critic: what GRPO drops from PPO',
    body: [
      `<p>PPO (lesson 8.13) needs a value network, also called the critic. It predicts the reward to come and feeds the advantage (lesson 8.12). It is another model to train and keep in memory. The R1 paper describes GRPO as the method ${qt('critic')}. The DeepSeekMath paper says ${qt('foregoes')}.</p>`,
      `<p>Our arithmetic, for the weights of Qwen3-8B (the saved weight files add to ${EXPR.weights}). If each network in a run were as large as that model, the weights alone would take: ${s.qwen.copies.map((c) => `${c.label}: ${c.n} ${c.key === 'grpo' ? 'copy' : 'copies'}, ${c.gb.toFixed(1)} GB`).join('; ')}. This is weights only. It leaves out gradients, optimizer state, the cache for generation and the activations. And a real reward model or value network is often a different size.</p>`,
      `<p>Where the KL term is off, TRL does not even load the reference copy. Its config docs: ${qt('trlRef')}. We have no measurement of a real run here; the table is arithmetic on file sizes.</p>`,
    ],
    callout: { kind: 'insight', text: 'No value network and no reward model: the checker and the group replace both.' },
    changes: [['-', 'the value network'], ['-', 'the reward model, when a checker exists']], metrics: chips('no critic', `${c1.n} copy, not ${c4.n}`, 'weights only'),
    scene: () => tableCard('Weights of Qwen3-8B, our arithmetic', [['setup', 14, 'start'], ['copies', 290, 'end'], ['GB', 406, 'end']],
      s.qwen.copies.map((c) => [c.label, String(c.n), c.gb.toFixed(1)]), 'copies held in memory'),
  },
  {
    short: 'Toy run', chapter: 'concept', title: 'Learning in the toy: three ways to score',
    body: [
      `<p>Now we let the toy learn. Each round: draw a group of ${s.G}, check it, take one gradient step, repeat. We ran ${s.iters} rounds, ${s.runs} times from the start, at rate ${s.lr}, and compared three scores for the same group. The <b>raw reward</b> uses the reward as it is. <b>Minus group mean</b> subtracts the average. <b>GRPO</b> subtracts the mean and divides by the standard deviation.</p>`,
      `<p>Mean final pass rate: ${f3(raw.meanJ)} with the raw reward, ${f3(mean.meanJ)} with the mean taken off and ${f3(grpo.meanJ)} with GRPO. The best style passes ${f2(s.BEST)}, so none is there yet after ${s.iters} rounds. Runs that ended with more than nine tenths on the best style: ${raw.best}, ${mean.best} and ${grpo.best} of ${s.runs}. Runs locked on a wrong style: ${raw.locked}, ${mean.locked} and ${grpo.locked}.</p>`,
      `<p>Our reading: with only zeros and ones, dividing by the standard deviation (std) gives the rare pass a bigger push (step four), so at a small rate GRPO moved faster. That is the toy's result only. The TRL docs also warn that the same scaling ${qt('trlBias')}, because easy and hard prompts get scaled differently.</p>`,
    ],
    callout: { kind: 'tip', text: 'In our toy the std division mostly acts as a bigger step for rare passes. It is not a new kind of learning.' },
    changes: [['+', 'three scores compared, same groups'], ['~', 'GRPO ahead at a small rate']], metrics: chips('three scores', `GRPO ${f3(grpo.meanJ)}`, `raw ${f3(raw.meanJ)}`),
    scene: () => barsCard('Mean pass rate after training', s.byMode.map((r) => ({ label: r.mode === 'grpo' ? 'GRPO' : r.mode === 'mean' ? 'minus mean' : 'raw reward', v: r.meanJ, text: f3(r.meanJ), color: r.mode === 'grpo' ? COL.hit : COL.mixed })), 'start was lower'),
  },
  {
    short: 'Rate, size', chapter: 'concept', title: 'Learning rate and group size',
    body: [
      `<p>Rate by rate, mean pass rate for raw, minus mean, GRPO: ${lr.map((x) => `rate ${x.lr}: ${x.rows.map((r) => f3(r.meanJ)).join(', ')}`).join('; ')}. The gap closes as the rate grows. Our reading: at a bigger rate the plain scores already take big steps, so the extra scale adds little. At the biggest rate the raw reward also locked ${lr[2].rows[0].locked} of ${s.runs} runs onto a wrong style; the other two locked ${lr[2].rows[1].locked} and ${lr[2].rows[2].locked}. One toy, one seed; not a rule.</p>`,
      `<p>Group size, with GRPO at rate ${s.lr}: ${G.map((x) => `a group of ${x.G} gave ${f3(x.res.meanJ)}, with ${x.res.meanZero.toFixed(1)} silent groups per run of ${s.iters}`).join('; ')}. The small group lost a large share of its rounds to silence. Past the middle size, the gain per extra reply got small.</p>`,
      `<p>A bigger group also costs more generation: each prompt needs that many replies before one step. Our reading: group size is a trade between silence and generation time, and the right value depends on how hard the prompts are. We found no source that gives a best value, so we give none. The Hugging Face course says groups are usually small: ${qt('hfGroup')}</p>`,
    ],
    callout: { kind: 'warn', text: 'A group that is too small wastes rounds on silence. A group that is too big wastes generation time.' },
    changes: [['~', 'the score gap shrinks at a big rate'], ['+', 'silent groups fall as the group grows']], metrics: chips('group size', `silent ${G[0].res.meanZero.toFixed(1)} to ${G[3].res.meanZero.toFixed(1)}`, 'generation cost'),
    scene: () => tableCard('GRPO by group size, in our toy', [['group', 14, 'start'], ['silent / run', 190, 'end'], ['pass rate', 300, 'end'], ['best', 406, 'end']],
      G.map((x) => [String(x.G), x.res.meanZero.toFixed(1), f3(x.res.meanJ), String(x.res.best)]), 'size trades off cost', 2),
  },
  {
    short: 'The loss', chapter: 'concept', title: 'The loss and its defaults',
    body: [
      `<p>The loss is the PPO clip from lesson 8.13, now fed the group advantage, with an optional KL term to a frozen reference (lesson 8.14): ${FORMULA.loss}. The DeepSeekMath run did one update per group, so the ratio is one and the clip never acts: ${qt('singleUpdate')} TRL can reuse a group for several updates, and then the clip matters.</p>`,
      `<p>The DeepSeekMath paper used a KL coefficient of ${f2(s.dsmath.klCoef)} and ${s.dsmath.group} replies per question. TRL v1.19.0 sets beta, the KL coefficient, to ${f2(s.trl.beta)} by default: ${qt('trlBeta')}. Then no reference model is loaded (step six). Several recent studies, the docs say, found the KL term not essential for GRPO. Our reading: the clip and a small rate become the only limits on drift, so you must watch the drift yourself (lesson 8.14).</p>`,
      `<p>Two more settings change the maths. The std division: the docs name it as a known source of a difficulty bias and let you turn it off with ${CMD.scale}. And how the loss averages over tokens: the config says of the original averaging, the loss type named after the paper: ${qt('trlLen')}. TRL's default loss type is a newer one that changes that normalisation. Our reading: these are the settings to write down with every run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write down beta, the std scaling and the loss type with every run. The defaults changed since the first paper.' },
    changes: [['~', 'KL term off by default in TRL'], ['~', 'std scaling and length normalisation are settings']], metrics: chips('defaults', `beta ${f2(s.trl.beta)}`, 'std scaling, loss type'),
    scene: () => textCard('Settings that change GRPO', [
      `replies per prompt: ${s.trl.numGenerations} by default`,
      `KL coefficient beta: ${f2(s.trl.beta)} by default`,
      'std scaling: on, can be turned off',
      'loss type: sets how tokens are averaged',
      'updates per group: one by default',
    ], 'check every default'),
  },
  {
    short: 'Real runs', chapter: 'concept', title: 'Two real runs, and the caveat',
    body: [
      `<p>Two published runs, both on much bigger setups than ours, and neither measured by us. DeepSeekMath-RL started from DeepSeekMath-Instruct 7B and trained with GRPO. GSM8K went from ${s.dsmath.gsmBefore} to ${s.dsmath.gsmAfter} percent and MATH from ${s.dsmath.mathBefore} to ${s.dsmath.mathAfter}. The paper describes how it scored the outputs: ${qt('rewardModel')} That run used a trained reward model, so it is GRPO, not yet GRPO with a verifiable reward.</p>`,
      `<p>DeepSeek-R1-Zero is the rule-based case. Its pass@1 (the share of problems solved on the first try) on AIME 2024, a maths competition set, rose from ${s.r1.aimeBefore} to ${s.r1.aimeAfter} percent during RL, in the paper's own figure. The paper also gives its reason for skipping a reward model: ${qt('noNeural')}.</p>`,
      `<p>Two cautions. These are one lab's results, each with its own base model and data, so we do not compare the two. And a rule can be gamed as well: our toy checker already accepts a reply that has the tag and the number, whatever the reasoning. The next lesson is about keeping the rule honest (lesson 8.20), and the one after about running it at scale (lesson 8.21).</p>`,
    ],
    callout: { kind: 'insight', text: 'The first GRPO paper used a reward model. Verifiable rewards came with R1-Zero.' },
    changes: [['+', 'two published GRPO results, as reported'], ['~', 'a rule can be gamed too']], metrics: chips('R1-Zero on AIME', `${s.r1.aimeBefore} to ${s.r1.aimeAfter} percent`, 'their setup, not ours'),
    scene: () => tableCard('Two real GRPO runs, as the papers report', [['run', 14, 'start'], ['reward from', 190, 'end'], ['before', 310, 'end'], ['after', 406, 'end']], [
      ['DeepSeekMath, MATH', 'reward model', String(s.dsmath.mathBefore), String(s.dsmath.mathAfter)],
      ['R1-Zero, AIME', 'rules', String(s.r1.aimeBefore), String(s.r1.aimeAfter)],
    ], 'rules or a model'),
  },
  {
    short: 'Watch', chapter: 'result', title: 'What to watch in a GRPO run',
    body: [
      `<p>Our reading, from the toy and the sources: log six things each round. The mean reward of the groups, which is the pass rate. The share of silent groups. The spread of rewards inside a group. The length of the replies, because the loss settings can push length one way (step nine). The KL to the reference, if beta is above zero. And a held-out score from a second check, because a rising pass rate on the training checker can hide a policy that has learnt the checker.</p>`,
      `<p>We found no primary source that gives a healthy range for any of these, so we give none. Compare with your own earlier runs, and change one setting at a time: group size, rate, beta, scaling.</p>`,
      `<p>What we could not show here: a real run. The toy has four answer styles and made-up pass rates, the weights table is arithmetic on file sizes, and the two published results are the papers' own. Next: rewards that do not get hacked, with verifiers, length penalties and overlong handling (lesson 8.20).</p>`,
    ],
    callout: { kind: 'tip', text: 'Log pass rate, silent share, reward spread, length, KL and a held-out score. Change one setting at a time.' },
    changes: [['+', 'six things to log']], metrics: chips('six logs', `silent ${pct(s.zero8, 1)} at start`, 'held-out score'),
    scene: () => textCard('During a GRPO run, log', [
      'pass rate of the groups',
      'share of silent groups',
      'spread of rewards inside a group',
      'length of the replies',
      'KL to the reference, if used',
      'a held-out score from another check',
    ], 'six things to log'),
  },
];

export const lesson = {
  id: 't8-grpo-verifiable-rewards', number: '8.19', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'GRPO and verifiable rewards',
  summary: 'How a policy learns from only right or wrong: a checker as the reward, a group of replies per prompt, the group-relative advantage, silent groups and what GRPO drops from PPO. A small seeded toy, plus the two papers and the TRL defaults.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: "8.20 Rewards that don't get hacked", nextHref: '#/8.20/1',
  metrics: [{ key: 'term', label: 'Term' }, { key: 'number', label: 'Number' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'What a verifiable reward is and what it can miss', step: 2 },
    { text: 'How the group gives each reply an advantage', step: 4 },
    { text: 'Why some groups teach nothing, and what drops out versus PPO', step: 5 },
    { text: 'The defaults and what to log in a run', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-grpo-verifiable-rewards.py', import.meta.url), 'Runs a small checker on five replies, draws groups from a four-style toy policy, computes the group advantage, compares three ways to score, and prints the silent-group chances and the weights arithmetic. Change the rate, the group size or the pass rates and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-grpo-verifiable-rewards/math.js'),
  },
};
