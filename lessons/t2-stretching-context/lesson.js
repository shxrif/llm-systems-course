// Lesson 2.11: Stretching context. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-stretching-context.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, EXT, TOY, PI, YARN, ADVICE, METHODS, WORK, DEEPER, SOURCES, CHECKED, fmtInt, f1, f2, f3, f4,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard } from '../prefix/lesson.js';

const s = story(), t = s.t, w = s.w, r = w.res, tr = t.res;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const name = (k) => METHODS.find(([m]) => m === k)[1];
const outTable = (title, hero, hot) => tableCard(title, [['method', 14, 'start'], ['pairs past training', 406, 'end']],
  METHODS.map(([k, n]) => [n, String(tr[k].out)]), hero, hot);

const steps = [
  {
    short: 'The wall', chapter: 'problem', title: 'A model stops at the length it was trained for',
    body: [
      `<p>Qwen3-8B's model card says: "${say('qNative')}" Its config.json allows ${fmtInt(CFG.maxPos)} positions (${code('cMax')}). Say you want ${fmtInt(EXT.target)} tokens, which is the trained length times ${EXT.factor}: ${EXPR.stretch}.</p>`,
      `<p>Just feeding in longer text does not work well. Rotary position (lesson 2.10) gives each pair of numbers in q and k an angle that grows with position, and a longer text asks for angles the model never saw. This lesson answers two questions: why that breaks the model, and how the three fixes (<b>interpolation</b>, <b>NTK-aware scaling</b> and <b>YaRN</b>) change the angles.</p>`,
      `<p>We use a toy head you can read in full (size ${TOY.dim}, trained on ${TOY.L} tokens, stretched by ${TOY.s}), then the same arithmetic on Qwen3-8B's head. The Python cell on this page prints every line quoted here. We ran no GPU and no model: every count and angle is our arithmetic from the config and the saved code and papers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stretching context means changing the angles, so that longer text still meets angles the model knows.' },
    changes: [['+', 'the goal: more tokens than training used']], metrics: chips('rotation angles', 'quality, maybe', `${fmtInt(EXT.target)} tokens`),
    scene: () => textCard('Qwen3-8B, from its model card', [
      `trained on ${fmtInt(EXT.orig)} tokens`,
      `wanted: ${fmtInt(EXT.target)} tokens`,
      `so stretch by ${EXT.factor}`,
    ], 'longer than training'),
  },
  {
    short: 'Why it breaks', chapter: 'concept', title: 'Slow pairs never finished a turn in training',
    body: [
      `<p>Each pair of numbers has its own speed (lesson 2.10). Count how many turns a pair makes while the model trains: ${raw(FORMULA.turns)}. A pair that makes many turns has shown the model every angle many times. A pair that makes less than one turn has shown only part of the circle.</p>`,
      `<p>On the toy, the four pairs make ${t.turns.map(f2).join(', ')} turns in ${TOY.L} tokens, so ${t.slow} pairs are short of a full turn. At ${t.Lx} tokens they reach angles never seen: ${tr.none.out} pairs are past their trained angles. In Qwen3-8B (head size ${CFG.headDim}, ${EXPR.pairs}), ${w.slow} pairs make less than one turn in ${fmtInt(EXT.orig)} tokens (our arithmetic), while ${w.fast} make more than ${EXT.betaFast}.</p>`,
      `<p>The PI paper describes what follows from unseen positions: "${say('piBad')}" The YaRN paper offers a reason, which it states as a presumption: a pair that never turns fully acts like a marker of absolute place, and a place beyond training is out of distribution (an input unlike anything seen in training).</p>`,
    ],
    callout: { kind: 'warn', text: 'The score depends on distance only, but the angles for a distance the model never saw are new numbers to it.' },
    changes: [['+', 'turns in training, per pair']], metrics: chips('slow pairs', 'unseen angles', `${w.slow} of ${w.P} pairs`),
    scene: () => tableCard('Toy: turns made in training', [['pair', 14, 'start'], ['turns', 230, 'end'], ['whole turn seen?', 406, 'end']],
      t.turns.map((x, i) => [String(i), f2(x), x >= 1 ? 'yes' : 'no']), 'slow pairs are short', 2),
  },
  {
    short: 'Interpolation', chapter: 'concept', title: 'Fix one: squeeze the positions (PI)',
    body: [
      `<p><b>Position interpolation</b> (PI) is the simplest fix: ${raw(FORMULA.pi)}. The authors: "${say('piKey')}" In vLLM's code for it the line is ${code('vLinear')}.</p>`,
      `<p>Our arithmetic for Qwen3-8B at factor ${EXT.factor}: the last position ${fmtInt(w.Lx - 1)} becomes ${f2(w.piLast)}, inside the trained range. On the toy, no pair is past its trained angles any more (${tr.pi.out}). The paper adds that this "${say('piNoWeights')}"</p>`,
      `<p>That removes the unseen angles. What it costs is the next step.</p>`,
    ],
    callout: { kind: 'tip', text: 'Interpolation means every new position is mapped to a place between old positions the model has seen.' },
    changes: [['+', 'positions divided by the factor']], metrics: chips('before the rotation', 'no new weights', 'no unseen angles'),
    scene: () => outTable('Toy: pairs past their trained angles', 'squeezed into range', 1),
  },
  {
    short: 'The price', chapter: 'concept', title: 'The price: neighbouring tokens look alike',
    body: [
      `<p>Dividing every position by ${EXT.factor} slows every pair by ${EXT.factor}, the fast ones too. In Qwen3-8B the fastest pair needs ${f2(w.waveFirst)} tokens per turn; after interpolation it needs ${f2(w.waveFirstPI)} (our arithmetic). Two tokens next to each other now differ by a quarter of the angle they used to, so telling them apart is harder.</p>`,
      `<p>We measured that on the toy with seeded random q and k (Park-Miller, ${TOY.draws} draws): the mean change of score between distance zero and distance one is ${f3(t.contrast.none)} unchanged and ${f3(t.contrast.pi)} with interpolation, ${f3(s.contrastPI)} of before. This is a toy, not a trained model. It only shows the direction.</p>`,
      `<p>The YaRN paper reports the same problem in practice: earlier PI fine-tunes "${say('ySafe')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Squeezing every pair equally throws away the fine detail that fast pairs carry.' },
    changes: [['-', 'fine position detail, for every pair']], metrics: chips('fast pairs', 'blurred neighbours', `${f3(t.contrast.pi)} vs ${f3(t.contrast.none)}`),
    scene: () => tableCard('Toy: change of score, distance zero to one', [['method', 14, 'start'], ['mean change', 406, 'end']],
      METHODS.map(([k, n]) => [n, f3(t.contrast[k])]), 'neighbours blur', 1),
  },
  {
    short: 'PI results', chapter: 'concept', title: 'What PI achieved, and what it needed',
    body: [
      `<p>Numbers from the PI paper, for a ${PI.model} model extended to ${fmtInt(PI.eval8k)} (their setting, not ours). Perplexity is how surprised the model is by the true next word, lower is better. On Proof-pile, tested at ${PI.ppl.evalLens.map(fmtInt).join(', ')} tokens: direct fine-tuning gave ${PI.ppl.ft.map(f2).join(', ')}, PI gave ${PI.ppl.pi.map(f2).join(', ')} (the two table rows as the paper prints them, the dashes being empty cells: ${code('piRowFt')} and ${code('piRowPi')}). PI gains more as the text grows than plain fine-tuning does.</p>`,
      `<p>Effective window, meaning the longest distance the model can use (passkey test: the model must find a short code hidden in a long text): direct fine-tuning moved it from ${fmtInt(PI.orig)} to ${fmtInt(PI.eff.ft)} after ${fmtInt(PI.eff.ftSteps)} steps. The paper: "${say('piFt')}". PI reached ${fmtInt(PI.eff.pi)} after ${fmtInt(PI.eff.piSteps)} steps.</p>`,
      `<p>It still needs a short fine-tune: without one, perplexity at that length was ${f2(PI.noTune.ppl[0])}, and ${f2(PI.noTune.ppl[1])} after ${fmtInt(PI.noTune.steps[1])} steps (PG19, ${PI.model}). The paper also reports "${say('piMinor')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'PI turns an impossible stretch into a short fine-tune, and it costs a little quality at the old length.' },
    changes: [['+', 'a short fine-tune is still needed']], metrics: chips(`${PI.model}, to ${fmtInt(PI.eval8k)}`, 'a short fine-tune', `${f2(PI.ppl.pi[2])} vs ${f2(PI.ppl.ft[2])} ppl`),
    scene: () => tableCard(`PI paper, ${PI.model}, Proof-pile`, [['tested at', 14, 'start'], ['fine-tune only', 230, 'end'], ['PI', 406, 'end']],
      PI.ppl.evalLens.map((n, i) => [fmtInt(n), f2(PI.ppl.ft[i]), f2(PI.ppl.pi[i])]), 'PI gains with length', 2),
  },
  {
    short: 'NTK-aware', chapter: 'concept', title: 'Fix two: change the base, not the positions',
    body: [
      `<p><b>NTK-aware</b> scaling leaves positions alone and changes the base of the angle formula (lesson 2.10): ${raw(FORMULA.ntkBase)}. The YaRN paper: "${say('yAware')}" The fastest pair keeps its angle, and the slowest is stretched by the full factor.</p>`,
      `<p>Our arithmetic for Qwen3-8B: ${raw(EXPR.base)}, so the base ${fmtInt(CFG.theta)} becomes ${fmtInt(w.nb)}. On the toy, the angle per token against the original is ${tr.ntk.ratio.map(f3).join(', ')} for the four pairs.</p>`,
      `<p>The catch is in the middle. The paper says ${code('yOob')}, and "${say('yBase')}" In our count, ${r.ntk.out} of Qwen3-8B's slow pairs still go beyond their trained turns, up to ${f2(r.ntk.worst)} times as many (pair ${r.ntk.worstPair}). For comparison, doing nothing leaves ${r.none.out} pairs past their trained angles, each at ${EXT.factor} times its trained turns. NTK-aware is milder, but it is not clean.</p>`,
    ],
    callout: { kind: 'tip', text: 'NTK-aware keeps fine detail and stretches the slow pairs, but the middle pairs are only partly fixed.' },
    changes: [['~', 'base changed, positions unchanged']], metrics: chips('the angle formula', 'one number to pick', `${r.ntk.out} pairs still past`),
    scene: () => tableCard('Toy: angle per token vs original', [['pair', 14, 'start'], ['PI', 170, 'end'], ['NTK-aware', 290, 'end'], ['by parts', 406, 'end']],
      t.th.map((_, i) => [String(i), f3(tr.pi.ratio[i]), f3(tr.ntk.ratio[i]), f3(tr.yarn.ratio[i])]), 'fast pairs kept', 3),
  },
  {
    short: 'By parts', chapter: 'concept', title: 'Fix three: treat each pair by what training showed it',
    body: [
      `<p>The YaRN paper's rules, in our words. A pair that turned many times only knows relative order: "${say('yRel')}" A pair that turned less than once carries place: "${say('yAbs')}" Pairs in between get a mix. The paper found borders of ${YARN.ab[0]} and ${YARN.ab[1]} turns work for the LLaMA family. The saved vLLM code names the two borders beta_fast (many turns) and beta_slow (few turns) and sets them in these lines: ${code('vBeta')} and ${code('vBetaSlow')}. Transformers has: ${code('hfDefaults')}.</p>`,
      `<p>The mix is a straight ramp along the pair number: ${raw(FORMULA.mix)}. Our arithmetic with the saved code: the toy (borders ${TOY.betaFast} and ${TOY.betaSlow} turns, as it has few pairs) keeps pair ${t.low} and stretches pair ${t.high} and up, kept share per pair ${t.keep.map(f2).join(', ')}. In Qwen3-8B the borders fall at pairs ${w.low} and ${w.high}: ${w.nKeep} pairs keep their angle, ${w.nMix} are mixed and ${w.nStretch} are stretched by ${EXT.factor}.</p>`,
      `<p>So no pair goes past its trained angles (${r.yarn.out}), and the fast pairs keep every bit of detail: the toy's mean change from distance zero to one is ${f3(t.contrast.yarn)}, against ${f3(t.contrast.pi)} for interpolation (a toy, not a trained model).</p>`,
    ],
    callout: { kind: 'insight', text: 'By parts: keep the fast pairs, stretch the slow pairs, blend the ones between.' },
    changes: [['+', 'a ramp between keeping and stretching']], metrics: chips('per pair', 'two borders to set', `${r.yarn.out} pairs past training`),
    scene: () => tableCard('Qwen3-8B: the pairs of one head', [['what happens', 14, 'start'], ['pairs', 406, 'end']], [
      ['angle kept', String(w.nKeep)],
      ['mixed', String(w.nMix)],
      [`stretched by ${EXT.factor}`, String(w.nStretch)],
    ], 'keep fast, stretch slow', 1),
  },
  {
    short: 'Attention factor', chapter: 'concept', title: 'YaRN adds one more knob: a temperature',
    body: [
      `<p>YaRN is by-parts plus one extra step. The paper: "${say('yTemp')}". It divides the scores by a constant before the softmax (lesson 0.5). The authors fitted that constant to perplexity "${say('yFit')}" Their recommended value for LLaMA models, where ln is the natural logarithm: ${raw(FORMULA.att)}.</p>`,
      `<p>Our arithmetic: at factor ${YARN.safeS} that is ${f3(w.mscale8)}, which matches the paper's own check. At Qwen3-8B's factor ${EXT.factor} it is ${f4(w.mscale)}. The code multiplies cos and sin by it (${code('vCos')}), so both q and k grow by that amount and the score by its square, ${f4(w.logitScale)}. The paper says "${say('yZero')}"</p>`,
      `<p>The authors write: "${say('yExtra')}". Their table: a ${YARN.s32.model} model stretched by ${YARN.s32.s} and fine-tuned briefly (sliding-window perplexity on long Proof-pile documents) scored ${f2(YARN.s32.ppl8k)} at ${fmtInt(PI.eval8k)} tokens and ${f2(YARN.s32.ppl128k)} at ${fmtInt(EXT.target)}. They also claim it beats the earlier methods. That is their claim, in their setting; we did not rerun it, and it says nothing about Qwen3-8B's quality.</p>`,
    ],
    callout: { kind: 'warn', text: 'The attention factor value was fitted on LLaMA models. For other models it is a default, not a measured optimum.' },
    changes: [['+', 'cos and sin scaled by one constant']], metrics: chips('the scores', 'no extra time', `scores ${f4(w.logitScale)} times`),
    scene: () => tableCard('Qwen3-8B, factor and attention factor', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['factor', String(EXT.factor)],
      ['attention factor', f4(w.mscale)],
      ['scores multiplied by', f4(w.logitScale)],
    ], 'a small constant', 2),
  },
  {
    short: 'In code', chapter: 'concept', title: 'The same idea in vLLM and Transformers',
    body: [
      `<p>vLLM v0.34.0 builds both candidate angle sets, the original ${code('vExtrap')} and the squeezed ${code('vInterp')}, then blends them with the ramp. It multiplies cos and sin by the attention factor, ${code('vCos')}, whose value is ${code('vMscale')}. The model card's command for it: ${code('qCmd')}.</p>`,
      `<p>Two traps (our reading of the saved code; we did not run it). First, Transformers v4.51.0 has the line ${code('hfFactor')}. With Qwen3-8B's limit that is ${EXPR.hf} = ${f2(w.hfFactor)}, so in that version the setting's factor field seems to be replaced by ${f2(w.hfFactor)}, and the attention factor would be ${f4(w.hfMscale)}, not ${f4(w.mscale)}. vLLM uses the factor field directly.</p>`,
      `<p>Second, vLLM's own NTK type is not the paper's formula: it divides by ${code('vNtk')}, so pair zero is scaled by ${f4(w.vllmNtkPair0)} where the paper leaves it unchanged. Same idea, different numbers. In both cases the check is to print the inverse frequencies and compare.</p>`,
    ],
    callout: { kind: 'warn', text: 'The same config can mean different angles in two libraries. Compare the printed numbers, not the setting names.' },
    changes: [['~', 'two libraries, read the setting differently']], metrics: chips('rope setup, at load', 'a few lines', `factor ${f2(w.hfFactor)} or ${f2(EXT.factor)}`),
    scene: () => textCard('One config, two readings (our reading)', [
      `vLLM: factor ${EXT.factor}`,
      `Transformers v4.51.0: factor ${f2(w.hfFactor)}`,
      'print the angles to be sure',
    ], 'check the numbers'),
  },
  {
    short: 'Static or dynamic', chapter: 'concept', title: 'Static or dynamic, and what Qwen advises',
    body: [
      `<p>With <b>static</b> scaling the factor is fixed, so short texts are also stretched. The model card says the frameworks "${say('qStatic')}", and advises: "${say('qAdvise')}" Its own example: "${say('qSmall')}"</p>`,
      `<p><b>Dynamic</b> scaling changes the factor with the current length: ${raw(FORMULA.dyn)}. The YaRN paper: "${say('yDyn')}". The card says Alibaba's own endpoint uses the dynamic kind, and the open frameworks the static kind.</p>`,
      `<p>Dynamic scaling changes a token's angles as the text grows. So the paper's note: "${say('yCache')}" That differs from the plain case of lesson 2.10, where the cache keeps keys already turned. Our reading: a fixed-angle setup can cache turned keys; a dynamic one cannot.</p>`,
    ],
    callout: { kind: 'tip', text: 'Turn stretching on only when you need long text, and pick the smallest factor that covers your longest prompt.' },
    changes: [['~', 'factor fixed, or following the length']], metrics: chips('at the setting', 'short text may lose', 'a fitting factor'),
    scene: () => textCard('Static vs dynamic scaling', [
      'static: one factor for every length',
      'dynamic: factor follows the text length',
      'open frameworks: static (model card)',
    ], 'match the factor to use'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'Stretching context, in one picture',
    body: [
      `<p>A rotary model fails on longer text because its slow pairs meet angles training never showed. Interpolation divides the positions, so no angle is new, at the price of blurring neighbours. NTK-aware scaling changes the base, keeping fast pairs and stretching slow ones, but the middle pairs are only partly fixed. YaRN decides pair by pair what training showed and adds a small constant on the scores.</p>`,
      `<p>For Qwen3-8B the model card validates ${fmtInt(EXT.target)} tokens with the YaRN setting; its words are ${code('qValid')}. What we did not show: any measured quality or speed on Qwen3-8B, and whether the model <i>uses</i> the extra length well. That is lesson 2.12. We ran no GPU.</p>`,
    ],
    callout: { kind: 'tip', text: 'Stretching is a change to angles. Check the angles, then test long texts, and keep short-text quality in view.' },
    changes: [['+', 'longer text without unseen angles']], metrics: chips('rope angles', 'quality trade', `${fmtInt(EXT.target)} tokens`),
    scene: () => textCard('Four ways, one question each', [
      'none: slow pairs meet new angles',
      'PI: no new angles, neighbours blur',
      'NTK-aware: keeps fast pairs, middle partly fixed',
      'YaRN: by parts, plus an attention factor',
    ], 'which pairs to change'),
  },
];

export const lesson = {
  id: 't2-stretching-context', number: '2.11', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Stretching context',
  summary: 'Why RoPE breaks past its training length, and how interpolation, NTK-aware scaling and YaRN change the angles, shown on a toy head and on Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '2.12 Does the model use its context?', nextHref: '#/2.12/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why longer text breaks a rotary model', step: 2 },
    { text: 'How interpolation and its price work', step: 4 },
    { text: 'How NTK-aware and by-parts scaling differ', step: 7 },
    { text: 'What YaRN adds and how to set it for Qwen3-8B', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-stretching-context.py', import.meta.url), `A toy head of size ${TOY.dim}, trained on ${TOY.L} tokens and stretched by ${TOY.s}: the angles of each method, which pairs leave their trained range, and how well neighbours are told apart. Then the same counts for Qwen3-8B. Change the factor or the borders and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-stretching-context/math.js'),
  },
};
