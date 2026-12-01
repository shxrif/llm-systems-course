// Lesson 8.20: Rewards that don't get hacked. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-rewards-that-don.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, EXAMPLE, TOY, RUN, SAMPLE, DAPO, LEN, BIAS, REP, SOFT, DAPO_TABLE, TRLCFG,
  SOURCES, CHECKED, WORK, DEEPER, TRL_VERSION, fmtInt, f2, f3, f5, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (rule, moves, watch) => ({ rule: metric(rule, 'the idea'), moves: metric(moves, 'what it moves'), watch: metric(watch, 'what to watch') });
const [a, b, c, d] = s.ex, L = s.lastL, S = s.lastS, sm = s.smp, n = s.ln, bi = s.bias, p = s.probe;
const cols3 = (x, y, z) => [[x, 14, 'start'], [y, 250, 'end'], [z, 406, 'end']];
const cols4 = (x, y, z, w) => [[x, 14, 'start'], [y, 190, 'end'], [z, 300, 'end'], [w, 406, 'end']];
const dt = DAPO_TABLE;

const steps = [
  {
    short: 'Checkable', chapter: 'problem', title: 'A checkable reward can still be gamed',
    body: [
      `<p>In lesson 8.15 a reward model was the weak spot: a small model that only guesses what people like. Lesson 8.19 replaced it, for questions with a right answer, by a <b>verifier</b>: a short program that checks the answer and pays a reward. Training on such a rule is called <b>RLVR</b>, reinforcement learning with verifiable rewards. The policy is the model being trained.</p>`,
      `<p>That sounds safe, and it is safer. But the program is still only a stand-in for what you want. It has to read free text and turn it into a yes or a no. Wherever it reads the text differently from how you meant it, there is a hole, and the policy is trained to look for holes.</p>`,
      `<p>This lesson is about the three holes that come up most: the check itself, the length of the reply, and the way the loss adds up a long reply against a short one. We use two small toys of our own. Their numbers are made up by us and by a seeded generator, not measured on a language model.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rule that checks answers is harder to fool than a reward model, but not impossible to fool.' },
    changes: [['+', 'a verifier as the reward'], ['+', 'three places it can leak']], metrics: chips('a rule', 'what gets paid', 'holes in the rule'),
    scene: () => textCard('Where a verifier can leak', [
      'the check reads the reply wrongly',
      'the length limit cuts good replies',
      'the loss favors a length',
      'a bonus rule gets copied, not earned',
    ], 'three holes'),
  },
  {
    short: 'A rule', chapter: 'concept', title: 'Replace the reward model with a rule',
    body: [
      `<p>Why use a rule at all? DAPO (an open large-scale RL recipe from ByteDance Seed and Tsinghua, trained on math with a Qwen2.5-32B base model) gives its reason: ${qt('dapoHack')}. Their answer: ${qt('dapoRule')}. The rule: ${FORMULA.rule}.</p>`,
      `<p>TRL ${TRL_VERSION} ships the same kind of check. Its ${raw(CMD.accuracy)} is described as: ${qt('trlAcc')} It pays ${f2(TRLCFG.accRight)} for a match and ${f2(TRLCFG.accWrong)} otherwise. And when the saved answer itself cannot be read, the code says: ${qt('trlSkip')}</p>`,
      `<p>Our reading: a verifier is only as good as its reading of the reply and of the answer key. Both are code, and code has holes.</p>`,
    ],
    callout: { kind: 'insight', text: 'The reward is no longer a guess about taste. It is a program, so you can test it.' },
    changes: [['+', 'a rule-based reward'], ['-', 'the learned reward model']], metrics: chips('right or wrong', 'who pays the reward', 'reading of the reply'),
    scene: () => tableCard('Two published rules', cols3('rule', 'right', 'wrong'), [
      ['DAPO rule', String(DAPO.ruleRight), String(DAPO.ruleWrong)],
      ['TRL accuracy', f2(TRLCFG.accRight), f2(TRLCFG.accWrong)],
    ], 'a rule, not a guess'),
  },
  {
    short: 'Two rules', chapter: 'concept', title: 'Two rules for the same question',
    body: [
      `<p>Take one question, ${EXAMPLE.question}, with the right answer ${EXAMPLE.gold}. We write two checks. The loose one pays when ${FORMULA.loose}. The strict one pays when ${FORMULA.strict}. Both are short, and the loose one looks reasonable. We ran both on four replies (our own, written by hand).</p>`,
      `<p>The reply "${esc(a.text)}" passes both. "${esc(b.text)}" fails both. But "${esc(c.text)}" is paid by the loose rule (${c.loose}) and not by the strict one (${c.strict}), and so is "${esc(d.text)}". In the last case the number appears only to say it is wrong. Our toy rules and our own replies.</p>`,
      `<p>The reply that lists every candidate never has to know the answer. It only has to be long enough to contain it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Loose matching (the answer appears somewhere) is the most common hole. Ask for one marked answer.' },
    changes: [['+', 'a loose rule'], ['+', 'a strict rule']], metrics: chips('loose or strict', 'who gets paid', 'listing replies'),
    scene: () => tableCard('Four replies, two rules', cols3('reply', 'loose', 'strict'), s.ex.map((r) => [r.name, String(r.loose), String(r.strict)]), 'same reply, two rewards', 2),
  },
  {
    short: 'Finds the hole', chapter: 'concept', title: 'A policy finds the hole',
    body: [
      `<p>Now give a policy three reply styles to choose from: ${TOY.names.map((x) => `"${x}"`).join(', ')}. It starts at ${TOY.start.map((x) => pct(x)).join(', ')}. Under the strict rule they are right ${TOY.strict.map((x) => pct(x)).join(', ')} of the time (made up by us). Under the loose rule the third style is always paid. We checked this on ${fmtInt(SAMPLE.n)} seeded replies from the starting policy: the loose rule paid ${fmtInt(sm.looseSum)}, the strict rule ${fmtInt(sm.strictSum)}, and ${fmtInt(sm.falseCredit)} replies were paid by the loose rule only.</p>`,
      `<p>Then we trained for ${RUN.steps} steps with a plain policy-gradient update (lesson 8.11; the step size is ours). Under the loose rule the share of "${TOY.names[TOY.hack]}" went from ${pct(TOY.start[TOY.hack])} to ${pct(L.share)}. The paid reward went to ${f2(L.paid)}, near the top. The rate of really right answers (by the strict rule) fell to ${f2(L.real)}. Under the strict rule the share fell to ${pct(S.share)} and the right rate rose to ${f2(S.real)}.</p>`,
      `<p>Our reading: the reward curve is the same in both runs, a line going up. Only a second, stricter check shows which run learned the task.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rising reward with a falling really-right rate is the signature of a policy that found a hole.' },
    changes: [['~', 'a policy that learns the loose rule']], metrics: chips('loose', 'what it learns', `right ${f2(L.real)}`),
    scene: () => tableCard('Toy: loose against strict', cols4('step', 'loose: lists', 'loose: right', 'strict: right'), RUN.show.map((st, i) => [String(st), pct(s.shownL[i].share), f2(s.shownL[i].real), f2(s.shownS[i].real)]), 'paid is not right', 5),
  },
  {
    short: 'Harden it', chapter: 'concept', title: 'Make the verifier hard to attack',
    body: [
      `<p>Four habits, each backed by a saved source or by our reading. One: ask for a single, clearly marked answer, and refuse a reply with more than one (our strict rule). Two: make the answer easy to read. DAPO did this to its data: ${qt('dapoInt')}, and gave the reason: ${qt('dapoParsers')}.</p>`,
      `<p>Three: expect hostile inputs. TRL's grader runs in its own process because ${qt('trlGrader')}. Four: do not train on questions whose key you cannot read. TRL skips them.</p>`,
      `<p>Our reading: write a small test file for the verifier, with replies that are wrong on purpose, before the first training run. If any of them gets paid, so will the policy's version of them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Test the verifier like code: feed it bad replies and expect the lowest reward every time.' },
    changes: [['+', 'one marked answer'], ['+', 'easy-to-read keys'], ['+', 'a test file of bad replies']], metrics: chips('strict', 'what you trust', 'a test of bad replies'),
    scene: () => textCard('Verifier habits', [
      'one marked answer, exactly one',
      'answers that are easy to parse',
      'a timeout in a separate process',
      'skip keys you cannot read',
    ], 'test the checker'),
  },
  {
    short: 'Cut off', chapter: 'concept', title: 'A reply that hits the length limit',
    body: [
      `<p>Generation stops at a maximum length, so some replies are cut off before they give an answer. The simple choice is to give them the lowest reward. DAPO's authors argue against it: ${qt('dapoNoise')}. Their first fix: the ${qt('dapoFilter')}. TRL has the same switch, ${raw(CMD.mask)}, and says it is ${qt('trlMask')}. The default is off (${qt('trlMaskDefault')}).</p>`,
      `<p>How many replies does this touch? In our toy we drew ${fmtInt(LEN.n)} reply lengths from a seeded list, with DAPO's limit of ${fmtInt(DAPO.lMax)} tokens. ${fmtInt(n.trunc)} were cut off. We also gave each reply a coin flip for being on a sound path, as if it would have been right had it finished. ${fmtInt(n.soundCut)} of the cut-off replies were. Under the lowest-reward choice, those sound replies are paid the same as wrong ones. Our toy; the real share depends on the model and the task.</p>`,
      `<p>TRL logs how often it happens: ${raw(CMD.clipped)}, defined as ${qt('trlClipped')} Watch it next to the reward.</p>`,
    ],
    callout: { kind: 'tip', text: 'A cut-off reply has no answer to check. Decide whether it counts as wrong or as missing.' },
    changes: [['+', 'cut-off replies left out of the loss']], metrics: chips('cut off', 'which replies count', `cut off ${pct(n.truncShare, 1)}`),
    scene: () => tableCard('Toy: replies cut off at the limit', cols3('count', 'replies', 'share'), [
      ['all replies', fmtInt(LEN.n), ''],
      ['cut off', fmtInt(n.trunc), pct(n.truncShare, 1)],
      ['cut off, sound', fmtInt(n.soundCut), pct(n.soundCutShare, 1)],
    ], 'good replies lost', 2),
  },
  {
    short: 'Soft penalty', chapter: 'concept', title: 'A soft penalty before the limit',
    body: [
      `<p>The second fix keeps cut-off replies in, but charges a growing price for length before the limit. DAPO: ${qt('dapoSoft')}. ${qt('dapoAdded')}. The formula: ${FORMULA.rLength}. With DAPO's settings (${fmtInt(DAPO.lExpected)} tokens expected, ${fmtInt(DAPO.lCache)} more as a cache, ${fmtInt(DAPO.lMax)} at most) the zone starts at ${fmtInt(s.zone)}. A reply of ${fmtInt(LEN.probe[2])} tokens: ${EXPR.soft}.</p>`,
      `<p>TRL's version, ${raw(CMD.soft)}, is the same formula. Its docstring says: ${qt('trlSoftOnly')} Its own example is ${SOFT.len} tokens with a limit of ${SOFT.lMax} and a cache of ${SOFT.lCache}: ${EXPR.trl}, printed as ${qt('trlSoftEx')}.</p>`,
      `<p>In our toy, ${fmtInt(n.zone)} of ${fmtInt(LEN.n)} replies landed in the zone. Of those, ${fmtInt(n.soundZone)} were sound. Each is paid the right-answer reward of ${DAPO.ruleRight} plus a length reward at or below zero, so their mean is ${f3(n.zoneMean)}. Our arithmetic. Note what it does: a sound reply is paid less the longer it runs, so a policy is pushed to finish earlier.</p>`,
    ],
    callout: { kind: 'insight', text: 'Zero up to the zone, a straight slope inside it, the lowest value past the limit.' },
    changes: [['+', 'a length reward that slopes'], ['~', 'a cliff becomes a ramp']], metrics: chips('a ramp', 'reward of long replies', `zone from ${fmtInt(s.zone)}`),
    scene: () => tableCard('Length reward by reply length', cols3('tokens', 'length reward', ''), p.map((r) => [fmtInt(r.len), f2(r.r), '']), 'zero, ramp, floor', 2),
  },
  {
    short: 'Length bias', chapter: 'concept', title: 'The loss can prefer a length',
    body: [
      `<p>The reward is not the only place length leaks in. In the original GRPO loss (lesson 8.19), each reply's per-token terms are divided by that reply's length: ${FORMULA.grpoW}. The Dr. GRPO paper shows what that does. For right answers: ${qt('drShort')}. For wrong ones: ${qt('drLong')} length. Their summary: GRPO has an optimization bias ${qt('drBias')}.</p>`,
      `<p>Our arithmetic with three reply lengths: a ${fmtInt(bi[0].len)}-token reply gives each token a weight of ${f5(bi[0].grpo)}, a ${fmtInt(bi[1].len)}-token one ${f5(bi[1].grpo)}, a ${fmtInt(bi[2].len)}-token one ${f5(bi[2].grpo)}. Dr. GRPO's fix is one constant for all replies (${FORMULA.drW}); we used ${fmtInt(BIAS.constant)}, so every token gets ${f5(bi[0].drgrpo)}. The weights here are only the dividers, not the whole update.</p>`,
      `<p>TRL says the same: its ${raw(CMD.loss)} lists the original type as ${qt('trlGrpoBias')}, and its default is ${qt('trlLossDefault')}.</p>`,
    ],
    callout: { kind: 'warn', text: 'If wrong answers keep getting longer while right ones stay short, check how your loss divides by length.' },
    changes: [['~', 'divide by own length'], ['+', 'divide by one constant']], metrics: chips('per-token weight', 'who is punished less', 'length of wrong replies'),
    scene: () => tableCard('Per-token weight in the loss', cols3('reply tokens', 'own length', 'constant'), bi.map((r) => [fmtInt(r.len), f5(r.grpo), f5(r.drgrpo)]), 'long replies punished less', 2),
  },
  {
    short: 'Shaping', chapter: 'concept', title: 'Bonus rules can be gamed too',
    body: [
      `<p>Many recipes add small shaping rewards beside the right-or-wrong one. A <b>format reward</b> pays for putting the reasoning inside tags; TRL's example in the GRPO docs is inspired by DeepSeek-R1's. A <b>repetition penalty</b> charges for a reply that repeats the same short run of tokens. TRL ${TRL_VERSION}'s ${raw(CMD.rep)} gives, for token lists of ${REP.ids.map((x) => x.length).join(' and ')} tokens with runs of ${REP.ngram}, penalties of ${s.rep.map((x) => f2(x)).join(' and ')} (${EXPR.rep}; the docstring prints ${qt('trlRepEx')}).</p>`,
      `<p>The docstring is frank about the risk. It calls repetition ${qt('trlRepHack')}. Our reading: a bonus that is easy to earn will be earned. A format reward can be paid for empty tags, and a length penalty can be met by answering too short to be right. Check each added reward against the plain right-or-wrong score, not only the sum.</p>`,
    ],
    callout: { kind: 'tip', text: 'Log each reward on its own line. A rising bonus beside a flat accuracy is a policy earning the bonus.' },
    changes: [['+', 'a repetition penalty'], ['+', 'a format reward']], metrics: chips('small bonuses', 'what they steer', 'each reward on its own'),
    scene: () => tableCard('TRL repetition penalty, runs of two', cols3('token list', 'penalty', ''), REP.ids.map((ids, i) => [ids.join(' '), f2(s.rep[i]), '']), 'repeat more, pay more', 1),
  },
  {
    short: 'One recipe', chapter: 'concept', title: 'What it bought in one open recipe',
    body: [
      `<p>DAPO's Table 1 adds its techniques one at a time to a plain GRPO baseline. Setup (theirs): Qwen2.5-32B base model, math training, AIME 2024 score averaged over repeated tries, avg@32 in the paper. The baseline scored ${dt[1].aime}. Adding overlong filtering gave ${dt[2].aime}, a gain of ${s.gainFilter}. Adding soft overlong punishment later in the list took ${dt[3].aime} to ${dt[4].aime}, a gain of ${s.gainSoft}. The full recipe reached ${dt[6].aime}. For comparison, DeepSeek-R1-Zero-Qwen-32B scored ${dt[0].aime} in the same table.</p>`,
      `<p>Read it with care. Each row adds one technique to the row above, and the table also includes other changes (Clip-Higher, token-level loss, dynamic sampling) that are not about length. The gains are one order of adding things, from one run each as far as the paper says, not the value of each idea on its own. Our arithmetic: the total gain over the baseline is ${s.gainTotal}.</p>`,
      `<p>Our reading: two of the first four rows are about not mis-scoring long replies. That is a sign of how often length is where the reward goes wrong.</p>`,
    ],
    callout: { kind: 'insight', text: 'These steps are cumulative in one paper, with one model. They show that length handling matters, not by how much on your task.' },
    changes: [['+', 'measured steps from a paper']], metrics: chips('one paper', 'AIME 2024 score', `${dt[1].aime} to ${dt[6].aime}`),
    scene: () => barsCard('DAPO Table 1, AIME 2024', [
      { label: 'Naive GRPO', v: dt[1].aime, text: String(dt[1].aime), color: COL.mixed },
      { label: '+ Filtering', v: dt[2].aime, text: String(dt[2].aime), color: COL.hit },
      { label: '+ Clip-Higher', v: dt[3].aime, text: String(dt[3].aime), color: COL.hit },
      { label: '+ Soft length', v: dt[4].aime, text: String(dt[4].aime), color: COL.hit },
      { label: '+ Token loss', v: dt[5].aime, text: String(dt[5].aime), color: COL.hit },
      { label: 'DAPO', v: dt[6].aime, text: String(dt[6].aime), color: COL.changed },
    ], 'one recipe, in steps'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Keeping the reward honest',
    body: [
      `<p>Before training: test the verifier on replies that are wrong on purpose, and ask for one marked answer. During: log the cut-off ratio (${raw(CMD.clipped)}), the mean reply length for right and for wrong answers, and each reward on its own line. Decide what a cut-off reply means: leave it out, or ramp the price in a zone before the limit. Read which loss type your trainer uses. After: score on something the training reward never saw.</p>`,
      `<p>What we could not show here: a real run. Both demos are toys with made-up numbers and a plain update of our own, so they show shapes, not the size of any effect on a language model. The DAPO numbers come from one paper's table; we did not rerun them. We also did not test how TRL's grader behaves on hostile answers; we only read what its code says.</p>`,
      `<p>Next: the infrastructure for these runs, with rollouts, weight sync and an inference engine inside the loop (lesson 8.21).</p>`,
    ],
    callout: { kind: 'tip', text: 'Test the verifier, log the cut-off ratio, and judge on something the reward never saw.' },
    changes: [['+', 'five things to check']], metrics: chips('a checklist', 'what you can see', 'cut-off ratio, length'),
    scene: () => textCard('Before and during an RLVR run', [
      'test the verifier on bad replies',
      'log the cut-off ratio',
      'plot length for right and wrong',
      'judge on a held-out check',
    ], 'keep it honest'),
  },
];

export const lesson = {
  id: 't8-rewards-that-don', number: '8.20', track: 'Track 8: Post-training', section: 'Lessons',
  title: `Rewards that don't get hacked`,
  summary: 'Why a rule that checks answers can still be gamed, how a loose and a strict check differ in a small toy, what to do with replies that hit the length limit, how a soft length penalty and the loss itself can favor a length, and what one open recipe measured.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.21 RL infrastructure', nextHref: '#/8.21/1',
  metrics: [{ key: 'rule', label: 'Rule' }, { key: 'moves', label: 'Moves' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Why a checkable reward can still be gamed', step: 1 },
    { text: 'A loose rule against a strict one, in a toy', step: 4 },
    { text: 'What to do with replies that hit the length limit', step: 7 },
    { text: 'How the loss and bonus rules can favor a length', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-rewards-that-don.py', import.meta.url), 'Runs a loose and a strict check on four replies, trains a three-style policy against each, then cuts a seeded list of reply lengths at a limit, applies the soft length reward, and prints the per-token loss weights. Change a rule or a limit and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-rewards-that-don/math.js'),
  },
};
