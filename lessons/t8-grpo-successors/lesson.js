// Lesson 8.20a: GRPO's successors. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-grpo-successors.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, SOURCES, CHECKED, WORK, DEEPER, DIFF, f2, f3, f4, pct, fmtInt, DAPO,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const chips = (term, number, watch) => ({ term: metric(term, 'the idea'), number: metric(number, 'the number'), watch: metric(watch, 'what to watch') });
const l = s.len, R = l.rows, D = s.diff, C = s.clip, Y = s.dyn, G = s.gs, T = s.table1;
const tone = (v) => (v > 0 ? 'right' : 'wrong');

const steps = [
  {
    short: 'Three papers', chapter: 'problem', title: 'One method, several complaints',
    body: [
      `<p>Lesson 8.19 built GRPO: a group of replies per prompt, an advantage from the group's own mean and standard deviation, and a clipped loss that averages over tokens. Lesson 8.20 covered rewards that resist hacking. After GRPO came out, teams who ran it at scale on long reasoning found that parts of it misbehave. Three papers each pointed at a different part, and TRL (the Hugging Face library for RL on language models) now has flags for them.</p>`,
      `<p>The question of this lesson: what do Dr. GRPO, DAPO and GSPO each change, and which problem does each change fix? We give each problem one small seeded toy so you can read every number. The toys use made-up lengths, rewards and noise. They show the arithmetic, not a measurement on a language model.</p>`,
      `<p>The map, so you can come back to it: <b>length bias</b> and <b>difficulty bias</b> (Dr. GRPO), <b>entropy collapse</b>, <b>silent groups</b> and <b>noisy overlong rewards</b> (DAPO), and a <b>token-level ratio</b> that does not match a reward for the whole reply (GSPO).</p>`,
    ],
    callout: { kind: 'insight', text: 'Each paper keeps the group idea and changes one piece around it: how the loss is averaged, the clip, the data, or the ratio.' },
    changes: [['+', 'three papers, each with a fix'], ['~', 'GRPO from lesson 8.19 stays the base']], metrics: chips('three fixes', 'Dr. GRPO, DAPO, GSPO', 'one flag each'),
    scene: () => textCard('Problem, then the paper that fixes it', [
      'length bias, difficulty bias: Dr. GRPO',
      'entropy collapse, silent groups: DAPO',
      'noisy reward on long replies: DAPO',
      'token ratio vs whole-reply reward: GSPO',
    ], 'one problem, one fix'),
  },
  {
    short: 'Length bias', chapter: 'concept', title: 'Dividing by length favours short replies',
    body: [
      `<p>The GRPO loss, as written, is ${FORMULA.grpoLoss}. A <b>token term</b> is the advantage times the policy ratio for one token (lesson 8.13). Dividing by the reply's own length makes every reply count the same in total, long or short. The Dr. GRPO paper says what that does to each token: ${qt('drShort')}. And for wrong replies: ${qt('drLong')}. The quote stops before the symbol for the reply's length in tokens, which is what "larger" refers to.</p>`,
      `<p>Our toy group has ${R.length} replies of ${R.map((r) => r.L).join(', ')} tokens. The two short ones are right and the two long ones are wrong, so the advantages are ${R.map((r) => f2(r.A)).join(', ')}. Under GRPO, the weight each token carries (times ${fmtInt(s.K)}, to read it easily) is ${R.map((r) => f2(r.grpo)).join(', ')}. The right reply of ${R[0].L} tokens weighs ${f2(l.rightRatio)} times more per token than the right reply of ${R[1].L} tokens. The wrong reply of ${R[3].L} tokens is punished ${f2(l.wrongRatio)} times less per token than the one of ${R[2].L}. Our arithmetic.</p>`,
      `<p>Our reading: a policy that follows this signal drifts toward short right answers and toward long wrong ones, because long wrong ones are the cheapest to be wrong in. The paper reports that GRPO keeps producing longer replies even when the reward gain slows, and says the length bias may be part of the cause; the toy only shows why the weights point that way. The same paper adds a finding about others: ${qt('drOthers')}</p>`,
    ],
    callout: { kind: 'warn', text: 'Per token, a long wrong reply is punished less than a short wrong one. The loss itself leans on length.' },
    changes: [['+', 'a per-token view of the GRPO loss'], ['~', 'long wrong replies are punished less per token']], metrics: chips('length bias', `${f2(l.wrongRatio)} to one`, 'right vs wrong lengths'),
    scene: () => tableCard('GRPO weight per token (times a thousand)', [['reply', 14, 'start'], ['tokens', 190, 'end'], ['advantage', 300, 'end'], ['per token', 406, 'end']],
      R.map((r) => [tone(r.A), String(r.L), f2(r.A), f2(r.grpo)]), 'short replies weigh more'),
  },
  {
    short: 'Token pool', chapter: 'concept', title: 'Two ways to stop dividing by length',
    body: [
      `<p>Dr. GRPO's change, in the paper's words: ${qt('drRemove')}. The length division becomes a constant. In TRL that is ${CMD.loss} set to the Dr. GRPO type, and the docs describe it this way: ${qt('trlDr')} The constant is the generation cap, ${fmtInt(s.maxTokens)} tokens in our toy.</p>`,
      `<p>DAPO makes a different change with the same aim. It adds up every token of every reply in the group and divides by the total, ${fmtInt(l.total)} tokens in our toy: ${FORMULA.dapoLoss}. The DAPO paper says why: ${qt('dapoLonger')}. After the change: ${qt('dapoInfluence')}. TRL's description of its default loss type: ${qt('trlDapo')}</p>`,
      `<p>Our arithmetic, per token times ${fmtInt(s.K)}: with the constant, every token carries the same size, ${f2(Math.abs(R[0].dr))}, whatever its reply's length. With the pool, every token carries ${f3(Math.abs(R[0].dapo))}. The push on a whole reply is now proportional to its length (for the constant: ${f2(R[0].totDr)} for ${R[0].L} tokens and ${f2(Math.abs(R[3].totDr))} for ${R[3].L}). Our reading: the two choices differ in scale and in how they behave across batches, and agree that a token should not weigh less because its reply is long.</p>`,
    ],
    callout: { kind: 'tip', text: 'Dr. GRPO divides by a constant, DAPO by all tokens of the group. In TRL both are a loss_type setting, and the default is the DAPO one.' },
    changes: [['+', 'a constant divisor, or one pooled count'], ['-', 'the division by each reply\'s own length']], metrics: chips('equal per token', `${f2(Math.abs(R[0].dr))} each`, 'length of the push'),
    scene: () => tableCard('Per-token weight, three ways', [['tokens', 14, 'start'], ['GRPO', 190, 'end'], ['Dr. GRPO', 300, 'end'], ['DAPO', 406, 'end']],
      R.map((r) => [String(r.L), f2(r.grpo), f2(r.dr), f3(r.dapo)]), 'equal weight per token'),
  },
  {
    short: 'Std division', chapter: 'concept', title: 'The standard deviation division weights prompts unevenly',
    body: [
      `<p>GRPO's advantage divides by the group's standard deviation (lesson 8.19): ${FORMULA.scale}. Dr. GRPO's second complaint is about that division. The paper says: ${qt('drDiff')} A prompt that nearly always passes or nearly always fails has a small spread, so it gets a big multiplier.</p>`,
      `<p>Our arithmetic, for a group of ${DIFF.G} replies with rewards of zero or one: ${D.map((d) => `${d.k} right gives a standard deviation of ${f3(d.sd)} and a multiplier of ${f3(d.scale)}`).join('; ')}. The prompt with ${D[0].k} right out of ${DIFF.G} counts ${f2(s.diffRatio)} times as much as the one with half right, though both have a mix of right and wrong.</p>`,
      `<p>The paper's remedy is to drop the division. TRL has it as ${CMD.scale}, and its docs say the paper ${qt('trlScale')}. Our reading: this is a choice about which prompts steer the update. With the division, the prompts with a mix of right and wrong in the middle get the smallest multiplier; without it, they count like any other.</p>`,
    ],
    callout: { kind: 'insight', text: 'Dividing by the std makes nearly-always-right and nearly-always-wrong prompts count more. Dr. GRPO removes the division.' },
    changes: [['-', 'the division by the group std'], ['~', 'prompts weigh by their mean-removed reward only']], metrics: chips('difficulty bias', `${f2(s.diffRatio)} times more`, 'rare pass vs half'),
    scene: () => barsCard('Multiplier from the std division', D.map((d) => ({ label: `${d.k} of ${DIFF.G} right`, v: d.scale, text: f2(d.scale), color: d.k === D[1].k ? COL.hit : COL.changed })), 'edges weigh more'),
  },
  {
    short: 'Clip-Higher', chapter: 'concept', title: 'A tight upper clip starves rare tokens',
    body: [
      `<p>The clip from lesson 8.13 stops one update from moving a token's probability too far: ${FORMULA.bound}. DAPO saw a side effect. Its paper: ${qt('dapoCollapse')}. <b>Entropy</b> is how spread out the token probabilities are; a low entropy means the policy repeats itself, and the replies in a group come out nearly the same.</p>`,
      `<p>The paper's explanation: ${qt('dapoUpper')}. Our arithmetic, with the paper's own two example probabilities. A token at ${C.rows[0].p} can rise to ${f4(C.rows[0].upLow)} when the upper epsilon is ${C.epsLow}, a rise of ${f4(s.riseLow)}. A token at ${C.rows[1].p} can rise to ${f2(C.rows[1].upLow)}, past one, so it is hardly held back at all.</p>`,
      `<p>DAPO's change, named Clip-Higher, uses two separate bounds: ${C.epsLow} below and ${C.epsHigh} above, the values it trained with. The rare token's room grows from ${f4(s.riseLow)} to ${f4(s.riseHigh)}, ${f2(C.room)} times as much. In TRL: ${CMD.high}. The docs say that if you leave it unset it copies the lower bound. We have the paper's claim that this keeps entropy up in its run; we ran nothing.</p>`,
    ],
    callout: { kind: 'tip', text: 'A tight upper clip lets likely tokens grow and keeps unlikely ones small. A higher upper bound gives exploration some room.' },
    changes: [['+', 'separate lower and upper clip bounds'], ['~', 'more room for low-probability tokens']], metrics: chips('Clip-Higher', `${f2(C.room)} times the room`, 'entropy'),
    scene: () => tableCard('Room above a rare token, old probability', [['upper bound', 14, 'start'], ['upper limit', 270, 'end'], ['rise', 406, 'end']], [
      [`${C.epsLow}`, f4(C.rows[0].upLow), f4(s.riseLow)],
      [`${C.epsHigh}`, f4(C.rows[0].upHigh), f4(s.riseHigh)],
    ], `token at ${C.rows[0].p}`),
  },
  {
    short: 'Silent groups', chapter: 'concept', title: 'Silent groups: sample more, keep the full batch',
    body: [
      `<p>A silent group is one where every reply got the same reward, so every advantage is zero (lesson 8.19). DAPO describes the cost: ${qt('dapoZero')} Its fix, Dynamic Sampling: ${qt('dapoOversample')}. So you draw extra prompts, throw the silent ones away, and keep drawing until the batch is full.</p>`,
      `<p>Our toy mix has seven prompts with pass rates ${s.mix.map(f2).join(', ')}, all made up. The chance that a group is silent is ${FORMULA.zero}. Averaged over the mix, the silent share is ${pct(Y[0].silent, 1)} for a group of ${Y[0].G} and ${pct(Y[1].silent, 1)} for a group of ${Y[1].G}, DAPO's group size. To keep ${fmtInt(s.batch)} useful prompts, you would draw about ${fmtInt(Y[1].need)} with groups of ${Y[1].G}, which is ${fmtInt(Y[1].extra)} extra. Our arithmetic.</p>`,
      `<p>The extra prompts cost generation time. The paper reports that overall training time was not significantly affected, because the model converged in fewer steps. That is its measurement on Qwen2.5-32B; we have none. Compare this with lesson 8.19, where we only counted silent groups. DAPO acts on them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Dynamic Sampling spends extra generation to keep every prompt in the batch useful.' },
    changes: [['+', 'draw extra prompts'], ['-', 'prompts where all replies agree']], metrics: chips('Dynamic Sampling', `${fmtInt(Y[1].need)} to fill ${fmtInt(s.batch)}`, 'generation cost'),
    scene: () => barsCard('Prompts to sample for a full batch', Y.map((y) => ({ label: `group of ${y.G}`, v: y.need, text: fmtInt(y.need), color: COL.changed })).concat([{ label: 'batch', v: s.batch, text: fmtInt(s.batch), color: COL.hit }]), 'extra prompts'),
  },
  {
    short: 'DAPO table', chapter: 'concept', title: 'DAPO adds its changes one by one',
    body: [
      `<p>The DAPO paper does not stop at those three. Its fourth change is about replies cut off at the length limit. By default a cut-off reply gets a punishing reward, which can mean ${qt('dapoNoise')}. It tries two remedies: ignoring the loss of cut-off replies, and a soft penalty that grows as a reply passes a limit. Lesson 8.20 covered both. TRL has the first as ${CMD.mask}, and its docs say: ${qt('trlMask')}.</p>`,
      `<p>Its Table 1 adds the pieces to a naive GRPO baseline one after another, scored on AIME 2024 (a maths competition set), avg@32 (the average over repeated samples), training Qwen2.5-32B: ${T.map((t) => `${t.name} ${t.v}`).join('; ')}. The reference run, DeepSeek-R1-Zero-Qwen-32B, is ${fmtInt(DAPO.r1zero)}. The final recipe ends ${fmtInt(s.gain)} points above the baseline.</p>`,
      `<p>Our reading, with a caution: the rows are added in one order, in one setup, on one model, and each row is one training run. So the gain between two rows is that step in that order, not a clean size for that technique. The paper says its release is ${qt('dapoOpen')}, so you can rerun it; we did not.</p>`,
    ],
    callout: { kind: 'warn', text: 'A table that adds changes one by one shows a path, not each change\'s own worth. Another order could give other numbers.' },
    changes: [['+', 'overlong filtering and soft punishment'], ['~', 'one setup, one order, one model']], metrics: chips('DAPO on AIME 2024', `${fmtInt(DAPO.baseline)} to ${fmtInt(DAPO.final)}`, 'their setup, not ours'),
    scene: () => barsCard('AIME 2024 score, DAPO Table 1', T.map((t, i) => ({ label: ['naive GRPO', '+ filtering', '+ Clip-Higher', '+ soft penalty', '+ token loss', '+ dynamic'][i], v: t.v, text: String(t.v), color: i === T.length - 1 ? COL.hit : COL.mixed })), 'added one by one'),
  },
  {
    short: 'Token ratio', chapter: 'concept', title: 'GSPO: the ratio is per token, the reward is per reply',
    body: [
      `<p>GRPO's clip uses a ratio per token: the new policy's probability of that token over the old policy's (lesson 8.13). The GSPO paper calls this a misfit: ${qt('gspoIll')}. Its argument: ${qt('gspoNoise')}. Its rule of thumb: ${qt('gspoUnit')}.</p>`,
      `<p>Our toy shows the shape of the problem with made-up noise, not a real policy. Give each token a random log-ratio, uniform up to plus or minus ${f2(s.noise)}, with a mean of zero: the policy has not moved on the whole. Clip each token at ${f2(s.eps)}. For replies of ${G.map((g) => g.n).join(', ')} tokens, the tokens clipped were ${G.map((g) => `${g.clipped} (${pct(g.share)})`).join(', ')}. Between ${pct(Math.min(...G.map((g) => g.share)))} and ${pct(Math.max(...G.map((g) => g.share)))} of tokens get clipped even though nothing systematic changed.</p>`,
      `<p>Our reading: the clip treats noise as signal. The longer the reply, the more such token ratios sit inside one reply, and the paper says the noise accumulates with length. A toy cannot show that the real policy does this. It shows that a per-token clip has no way to tell noise from a real move.</p>`,
    ],
    callout: { kind: 'insight', text: 'With zero real change, a per-token clip still cuts a large share of tokens, just from noise.' },
    changes: [['+', 'a noise-only toy for token ratios'], ['~', 'clip counts noise as signal']], metrics: chips('token-level clip', `up to ${pct(Math.max(...G.map((g) => g.share)))}`, 'noise only, made up'),
    scene: () => barsCard('Tokens clipped by noise alone', G.map((g) => ({ label: `${g.n} tokens`, v: g.share, text: pct(g.share), color: COL.changed })), 'clipped by noise'),
  },
  {
    short: 'Sequence ratio', chapter: 'concept', title: 'GSPO: one ratio for the whole reply',
    body: [
      `<p>GSPO's change: ${qt('gspoClip')}. The ratio of a reply is ${FORMULA.seq}. Averaging first keeps replies of different lengths on one scale. The paper's reason: ${qt('gspoNorm')}.</p>`,
      `<p>Our toy, same noise: the sequence ratio for the three replies is ${G.map((g) => f3(g.s)).join(', ')}, all well inside the range of ${f2(s.eps)}, so none is clipped. Without the averaging, the plain sum of the log-ratios comes to ${G.map((g) => f2(g.sum)).join(', ')}. Its size depends on how many tokens there are, so replies of different lengths would need different clip ranges. Our arithmetic on made-up noise.</p>`,
      `<p>For its main test the paper says: ${qt('gspoSetup')}, a mixture-of-experts model (one that sends each token to only a few of many expert sub-networks). The paper's clip ranges were ${f4(s.gspo.low)} and ${f4(s.gspo.high)}, against ${f2(s.gspo.grpoLow)} and ${f2(s.gspo.grpoHigh)} for GRPO: our arithmetic puts the lower one ${fmtInt(s.gspoRatio)} times narrower. The two ratios have different scales (one per reply, one per token), so the paper itself expects the ranges to differ by orders of magnitude. It reports ${qt('gspoFrac')}, and that GRPO needed a stabilizing trick for mixture-of-experts RL (Routing Replay) where ${qt('gspoMoe')}. These are the authors' results on their model.</p>`,
    ],
    callout: { kind: 'insight', text: 'GSPO clips whole replies. In the paper\'s run it clips far more tokens than GRPO and still trains better.' },
    changes: [['+', 'a sequence-level ratio'], ['-', 'the per-token ratio']], metrics: chips('GSPO', `${fmtInt(s.gspoRatio)} times narrower`, 'clip range, their run'),
    scene: () => tableCard('Our noise toy: token vs sequence', [['tokens', 14, 'start'], ['clipped', 190, 'end'], ['reply ratio', 406, 'end']],
      G.map((g) => [String(g.n), g.clipped + ' tokens', f3(g.s)]), 'one ratio per reply'),
  },
  {
    short: 'In TRL', chapter: 'concept', title: 'Where the flags are in TRL',
    body: [
      `<p>In TRL v1.19.0, the library's config class for GRPO has a flag for each change: ${CMD.loss} with the Dr. GRPO or DAPO type, ${CMD.scale} for the std division, ${CMD.high} for Clip-Higher, ${CMD.mask} for ignoring cut-off replies, and ${CMD.level} for GSPO. The docs on the last one: ${qt('trlSeq')}.</p>`,
      `<p>The defaults matter more than the names. The loss type defaults to the DAPO one, the std scaling is on, the upper clip copies the lower one, and the ratio is per token. Lesson 8.19 said TRL's defaults moved on from the first GRPO paper; this is how. The same config lists newer loss types as well; we did not read their papers and do not teach them here.</p>`,
      `<p>verl, the library DAPO's paper builds on, also has settings for these changes. We did not read its docs for this lesson, so we state no flag names for it. Check the version you install.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the config of the library version you run. A name like GRPO can hide the DAPO loss, with the std scaling on.' },
    changes: [['+', 'five flags mapped to five changes'], ['~', 'defaults differ from the first paper']], metrics: chips('flags', 'loss, scale, clip, level', 'defaults'),
    scene: () => textCard('TRL flags for each change', [
      'loss_type: dr_grpo, dapo',
      'scale_rewards: false turns std off',
      'epsilon_high: Clip-Higher',
      'mask_truncated_completions: overlong',
      'importance_sampling_level: sequence',
    ], 'one flag per change'),
  },
  {
    short: 'Which fix', chapter: 'result', title: 'Which problem, which fix, what we did not test',
    body: [
      `<p>The summary, as a table. Length bias: a constant divisor (Dr. GRPO) or one pooled count (DAPO). Difficulty bias: drop the std division (Dr. GRPO). Entropy collapse: a higher upper clip (DAPO). Silent groups: sample more and drop them (DAPO). Noisy rewards on cut-off replies: ignore or soften them (DAPO). Ratio per token against a reward per reply: one ratio per reply (GSPO).</p>`,
      `<p>Our reading: these are separate fixes for separate symptoms. A run that gets longer and longer on wrong answers points at the length terms. A run whose replies come out the same points at entropy and the clip. The GSPO paper's own runs used a large mixture-of-experts model, where it says GRPO was unstable without Routing Replay; it does not say how the change helps elsewhere. We found no source that ranks the fixes for a given model, so we do not either.</p>`,
      `<p>What we could not show: any real run. Every toy here uses made-up lengths, rewards and noise. The numbers on AIME 2024, the clip ranges and the clipped-token comparison are the papers', from their own models and setups. We have not checked that any flag reproduces them. Next: the full reasoning-model recipe, where these settings meet a whole training pipeline (lesson 8.20b).</p>`,
    ],
    callout: { kind: 'tip', text: 'Match the symptom to the fix, change one setting at a time, and write down the loss settings with every run.' },
    changes: [['+', 'a map from symptom to fix']], metrics: chips('six problems', 'three papers', 'one change at a time'),
    scene: () => tableCard('Problem and fix', [['problem', 14, 'start'], ['fix', 406, 'end']], [
      ['length bias', 'constant or token pool'],
      ['difficulty bias', 'no std division'],
      ['entropy collapse', 'higher upper clip'],
      ['silent groups', 'sample more'],
      ['token vs reply', 'sequence ratio'],
    ], 'symptom to fix'),
  },
];

export const lesson = {
  id: 't8-grpo-successors', number: '8.20a', track: 'Track 8: Post-training', section: 'Lessons',
  title: "GRPO's successors",
  summary: 'What Dr. GRPO, DAPO and GSPO change in GRPO and which problem each fixes: the length division, the std division, the upper clip, silent groups, and the per-token ratio. Five small seeded toys, plus the three papers and the TRL flags.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.20b The full reasoning-model recipe', nextHref: '#/8.20b/1',
  metrics: [{ key: 'term', label: 'Term' }, { key: 'number', label: 'Number' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Why dividing by length and by std skews GRPO, and the two fixes', step: 3 },
    { text: 'What Clip-Higher and Dynamic Sampling change in DAPO', step: 6 },
    { text: 'Why GSPO uses one ratio per reply', step: 9 },
    { text: 'Which TRL flag matches which change', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-grpo-successors.py', import.meta.url), 'Runs the five toys: the per-token weight under three ways of averaging, the std multiplier, the room above a rare token, the extra prompts that Dynamic Sampling needs, and the token-level and reply-level ratios under made-up noise. Change the lengths, bounds or noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-grpo-successors/math.js'),
  },
};
