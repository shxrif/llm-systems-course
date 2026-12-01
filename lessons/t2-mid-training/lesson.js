// Lesson 2.20: Mid-training. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-mid-training.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, LEN, QWEN, SMOL, SMB, smbCalc, LLAMA, MINI, RB, TOY, RUNS, WORK, DEEPER, SOURCES, CHECKED,
  fmtInt, f1, f3, pct, times, gflop,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy, c = s.c, sb = smbCalc();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const T = (x) => `${x}T`;
const run = (k) => RUNS.find((r) => r.key === k).name;
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The plan', chapter: 'problem', title: 'A training run is not one fixed mix',
    body: [
      `<p>You might picture pre-training as one long pass over one big pile of text. Model reports describe something else: stages. Qwen3's report lists three. The first: "${qt('qS1')}" The second: "${qt('qS2')}" The third: "${qt('qS3')}"</p>`,
      `<p>Two words first. A <b>sequence length</b> is how many tokens one training row holds. The <b>learning rate</b> is the size of each weight update (lesson 1.8). Across the stages the data mix, the learning rate and the length all change on purpose, and the report puts the whole run at "${qt('qTotal')}".</p>`,
      `<p>Our arithmetic: the second stage holds at most ${pct(s.qwen.s2Share)} of the tokens of the first two (the first is "over" ${T(QWEN.s1T)}, so the true share is a little lower). This lesson asks: why change the mix over time, what annealing is, and why long context comes last. Our running example is Qwen3-8B; we ran no GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'A run has stages: the mix, the learning rate and the length are changed on purpose.' },
    changes: [['+', 'stages instead of one fixed mix']], metrics: chips('whole run', 'planned in advance', 'stages with a reason'),
    scene: () => tableCard('Qwen3 pre-training stages', [['stage', 14, 'start'], ['tokens', 250, 'end'], ['length', 406, 'end']], [
      ['general', `over ${T(QWEN.s1T)}`, fmtInt(QWEN.ctx[0])],
      ['reasoning', `about ${T(QWEN.s2T)}`, fmtInt(QWEN.ctx[1])],
      ['long context', 'hundreds of billions', fmtInt(QWEN.ctx[2])],
    ], 'three stages', -1),
  },
  {
    short: 'The word', chapter: 'concept', title: 'Mid-training: what the word covers',
    body: [
      `<p>The Smol Training Playbook, a Hugging Face guide, opens its chapter like this: "${qt('stages')}" It also uses the word for a separate step: continued pre-training "${qt('midName')}" (SFT, supervised fine-tuning, means training on examples of good answers.)</p>`,
      `<p>Our reading: the word has two uses, the late stages inside one pre-training run, and a further run on a finished base model. This lesson is mostly about the first. The playbook's small model, SmolLM3, shows it in three stages: "${qt('smStage1')}", "${qt('smStage2')}", "${qt('smStage3')}".</p>`,
      `<p>Look at what changes: the data gets better, and the last stage is also where the learning rate falls. The next steps take these two changes apart.</p>`,
    ],
    callout: { kind: 'tip', text: 'Mid-training is the late part of the run: better data, a falling learning rate, then longer text.' },
    changes: [['+', 'later stages with better data']], metrics: chips('after the base stage', 'part of the token budget', 'a tuned final model'),
    scene: () => barsCard('SmolLM3 tokens per stage', SMOL.map((x, i) => ({ label: x.name === 'quality' ? 'high quality' : x.name, v: x.T, text: T(x.T), color: i === 0 ? COL.own : COL.hit })), 'stage by stage'),
  },
  {
    short: 'Recent data', chapter: 'concept', title: 'The model follows its recent data',
    body: [
      `<p>To see why timing matters we use a toy you can read in full. The "model" is one number w that tries to match its data. Each step it moves toward a sample x by a fraction of the gap: ${raw(CMD.rule)}. The fraction is the learning rate, ${TOY.lr} here. Old samples fade step by step, and recent ones leave the most trace.</p>`,
      `<p>Two data sources. A is plentiful, noisy and a little off: mean ${TOY.a.mean}, spread ${TOY.a.sigma}. B is clean: mean ${TOY.b.mean}, which is the truth, spread ${TOY.b.sigma}. Every run takes ${fmtInt(TOY.steps)} steps, and each run that uses B uses exactly ${fmtInt(TOY.bSteps)} samples of B (${pct(s.bShare, 0)}). Only where they sit differs: first, spread out, or last. Each run is repeated ${TOY.trials} times; "typical error" is the root-mean-square gap to the truth.</p>`,
      `<p>Result, with the learning rate falling at the end in all but the first run (next step): B first gives ${f3(t.first.rms)}, the same as no B at all (${f3(t.wsd.rms)}), because the early samples have faded by the end. B spread out gives ${f3(t.spread.rms)}. B last gives ${f3(t.last.rms)}.</p>`,
      `<p>Our reading: a model that keeps learning leaves the most trace from what it saw last. A real network does not forget as neatly as one number, so read this as the idea, not the size of the effect.</p>`,
    ],
    callout: { kind: 'insight', text: 'In the toy the same clean samples help only when they come at the end.' },
    changes: [['+', 'the same data, a different place']], metrics: chips('the last steps', 'no extra data', `error ${f3(t.last.rms)} with B last`),
    scene: () => tableCard('Toy: where the clean data sit', [['run', 14, 'start'], ['typical error', 406, 'end']],
      RUNS.slice(1).map((r) => [r.name, f3(t[r.key].rms)]), 'order matters', 3),
  },
  {
    short: 'Anneal', chapter: 'concept', title: 'Annealing: let the learning rate fall',
    body: [
      `<p>To <b>anneal</b> is to lower the learning rate to nearly zero at the end. With a high rate each step shakes the weights; with a small one the model averages over many samples. In the toy, falling to zero in the last ${fmtInt(TOY.decay)} steps cut the typical error from ${f3(t.const.rms)} to ${f3(t.wsd.rms)}, with the same noisy data.</p>`,
      `<p>The shape is flat, then straight down: the warmup-stable-decay schedule of lesson 1.8. How long should the decay be? MiniCPM's authors report: "${qt('mcDecay')}" Llama 3's report: "${qt('llFinal')}" Qwen3's second stage says "${qt('qS2')}"</p>`,
      `<p>Our arithmetic: Llama 3's final ${LLAMA.annealM}M tokens are one in ${fmtInt(s.llama.oneIn)} of its ${LLAMA.totalT}T tokens ("${qt('llTotal')}"), MiniCPM's decay is about ${MINI.decayPct}% of tokens, SmolLM3's third stage is ${pct(s.smol[2].share)} of its tokens. Our reading: there is no standard length; labs choose it, and MiniCPM found a very short decay fell short. Llama 3 also averaged checkpoints during the anneal: "${qt('llAvg')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan the decay as a stage of its own: choose its length, and decide what data enters with it.' },
    changes: [['+', 'learning rate falls to near zero at the end']], metrics: chips('the final stage', 'a share of the tokens', `${f3(t.wsd.rms)} against ${f3(t.const.rms)}`),
    scene: () => tableCard('How long the decay is', [['run', 14, 'start'], ['final decay', 406, 'end']], [
      ['MiniCPM', `${MINI.decayPct}% of tokens`],
      ['SmolLM3', `${pct(s.smol[2].share)} of tokens`],
      ['Llama 3 405B', `${LLAMA.annealM}M tokens`],
    ], 'no standard length', -1),
  },
  {
    short: 'The mix', chapter: 'concept', title: 'What goes in at the end',
    body: [
      `<p>The decay is also when the mix changes. Llama 3's report: "${qt('llAnneal')}" And: "${qt('llMix')}" On its small model the effect was large: "${qt('llGain')}" The sentence does not say whether these are points or relative gains.</p>`,
      `<p>The same report adds: "${qt('ll405')}" Our reading: the benefit is biggest where the model has most to gain. It also says: "${qt('llNoBench')}" Benchmark leaks are the subject of lesson 2.21.</p>`,
      `<p>Why the end? MiniCPM's authors plan it this way: "${qt('mcPlan')}" And they warn: "${qt('mcRepeat')}" Our reading: a small, very good set is best spent once, at the end, not repeated through a run without a known end. SmolLM3 did the same in its third stage: "${qt('smStage3')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Save a small set of very good data for the decay, where each sample is used once.' },
    changes: [['~', 'the mix leans to the best data']], metrics: chips('the decay stage', 'a small share of tokens', `${f1(LLAMA.gsm)}% on GSM8k`),
    scene: () => barsCard('Llama 3 8B: gain from annealing', [
      { label: 'GSM8k', v: LLAMA.gsm, text: `${f1(LLAMA.gsm)}%`, color: COL.hit },
      { label: 'MATH', v: LLAMA.math, text: `${f1(LLAMA.math)}%`, color: COL.hit },
    ], 'small model gains'),
  },
  {
    short: 'Plan or react', chapter: 'concept', title: 'Planned changes and reactive ones',
    body: [
      `<p>Some changes are booked in advance, as in SmolLM3's three stages. Others come from watching the run. The playbook: "${qt('reactiveDef')}" Its example: "${qt('reactive')}"</p>`,
      `<p>That points to the main use: fixing a gap. The playbook also says when it is not worth it: mid-training is "${qt('whenNot')}". Our reading: look at the skill you want first; if the base model already has it, the late stage will give little.</p>`,
      `<p>Our reading: keep the test sets out of the late mix, as the Llama 3 report says it did (earlier in this lesson); otherwise a score gain could be memory, not skill.</p>`,
    ],
    callout: { kind: 'warn', text: 'Keep the test sets out of the late mix, or the gain cannot be trusted.' },
    changes: [['+', 'a gap found, then a dataset made']], metrics: chips('during the run', 'a new dataset', 'fills a weak skill'),
    scene: () => textCard('Two ways to change the mix', [
      'planned: better data booked for a stage',
      'reactive: a gap found while training',
      'skip it if the base model has the skill',
      'keep test sets out of the mix',
    ], 'plan, or react'),
  },
  {
    short: 'Why last', chapter: 'concept', title: 'Why long context comes last',
    body: [
      `<p>Llama 3's report says why: "${qt('llLong')}" The playbook agrees: "${qt('smWhy')}"</p>`,
      `<p>Our arithmetic for Qwen3-8B (${CFG.layers} layers, ${CFG.heads} heads of size ${CFG.headDim}, from its config.json), counting multiply-adds only, for one token in a forward pass: ${raw(FORMULA.token)}. The weights part is about ${gflop(c.short.dense)} (our count gives ${fmtInt(s.p.nonEmb)} weights outside the embedding table, matching the model card's line "${qt('card')}" up to rounding; the output layer comes on top). The attention part is ${EXPR.attn}, with half the row seen on average.</p>`,
      `<p>At ${fmtInt(LEN.short)} the attention part is ${gflop(c.short.attn)}, ${pct(c.short.share)} of a token's cost. At ${fmtInt(LEN.long)} it is ${gflop(c.long.attn)}, ${pct(c.long.share)}: a token costs ${times(c.long.ratio)} as much. At ${fmtInt(LEN.target)} it would cost ${times(c.target.ratio)}. We count multiply-adds, not time. Our reading: so the extra is paid only on the few tokens that need long rows.</p>`,
    ],
    callout: { kind: 'insight', text: 'A token costs more the longer its row; train long only on the last few tokens.' },
    changes: [['+', 'attention work grows with the row length']], metrics: chips('the last stage', `${times(c.long.ratio)} per token`, `${pct(c.long.share, 0)} is attention`),
    scene: () => tableCard('Cost of one token, Qwen3-8B (our arithmetic)', [['length', 14, 'start'], ['attention share', 250, 'end'], ['cost', 406, 'end']], [
      [fmtInt(LEN.short), pct(c.short.share), times(c.short.ratio)],
      [fmtInt(LEN.long), pct(c.long.share), times(c.long.ratio)],
      [fmtInt(LEN.target), pct(c.target.share), times(c.target.ratio)],
    ], 'longer costs more', 1),
  },
  {
    short: 'In steps', chapter: 'concept', title: 'Raise the length in steps',
    body: [
      `<p>How many tokens does the long stage need? The playbook cites research: "${qt('smFew')}" Qwen3's third stage used "${qt('qS3')}"</p>`,
      `<p>Llama 3 went slowly: "${qt('llSix')}" "${qt('llTokens')}" It moved on only when "${qt('llAdapt')}" SmolLM3 also went in stages: "${qt('smSeq')}" It also found: "${qt('smFresh')}"</p>`,
      `<p>Our reading: each step is a small change, so the model keeps what it knows and adapts, and a check between steps catches a break early.</p>`,
    ],
    callout: { kind: 'tip', text: 'Climb in steps and test between them; do not jump to the final length.' },
    changes: [['+', 'one length step, one check']], metrics: chips('the long stage', 'a late, short stage', 'adapts at each step'),
    scene: () => tableCard('How labs climbed', [['model', 14, 'start'], ['length steps', 406, 'end']], [
      ['Llama 3 405B', `${LLAMA.stages} steps`],
      ['SmolLM3', 'two steps'],
      ['Qwen3', 'one stage'],
    ], 'step by step', -1),
  },
  {
    short: 'Mix and base', chapter: 'concept', title: 'Short documents stay in; the RoPE base rises',
    body: [
      `<p>What do the long-stage rows hold? Not only long text. Qwen3's report: "${qt('qMix')}" The long-context study by Gao and co-authors found: "${qt('gaoMix')}" and "${qt('gaoLen')}"</p>`,
      `<p>The second change is the RoPE base (lesson 2.11): a bigger base slows the rotation, so far-apart positions stay apart. Qwen3: "${qt('qAbf')}". Qwen3-8B's config.json holds that value: ${fmtInt(CFG.theta)}. SmolLM3: "${qt('smTheta')}" And: "${qt('smTen')}"</p>`,
      `<p>Our reading: the base is tuned like any setting. Go up with each length step, and stop where short-context scores begin to drop.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep good short documents in the long stage, and raise the RoPE base with each step.' },
    changes: [['~', 'RoPE base raised for the longer rows']], metrics: chips('rotary position', 'a setting, no extra cost', 'long text, short kept'),
    scene: () => tableCard('RoPE base in the long stage', [['model', 14, 'start'], ['base', 406, 'end']], [
      ['Qwen3', `${fmtInt(QWEN.abfFrom)} to ${fmtInt(QWEN.abfTo)}`],
      ['SmolLM3', `${RB.smol[0]}M, then ${RB.smol[1]}M`],
      ['SmolLM3, too big', `${RB.tooBig}M`],
    ], 'the base grows', 2),
  },
  {
    short: 'Did it work', chapter: 'concept', title: 'Check that the stage worked',
    body: [
      `<p>Two checks. First, short tasks must not suffer: "${qt('gaoShort')}" and Llama 3 moved on only after "${qt('llAdapt')}"</p>`,
      `<p>Second, long tasks must pass at the new length. The playbook warns about noise: "${qt('smHelmet')}", so it used RULER (lesson 2.12). Our reading: use the same fixed tests before and after, and repeat with a second seed.</p>`,
      `<p>Past the trained length, YaRN (lesson 2.11) is used when the model reads. Qwen3's report: it is used "${qt('qYarn')}" Qwen3-8B was trained to ${fmtInt(LEN.long)}, so ${EXPR.target}. Our reading: the playbook's finding points the same way, that training nearer the target length helps: "${qt('smYarn')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A long-context gain means little if short-context scores fell.' },
    changes: [['+', 'short and long checks after each step']], metrics: chips('after each step', 'a fixed test set', 'short scores recovered'),
    scene: () => textCard('Checks after a long-context step', [
      'short tasks: back to where they were',
      'long tasks: pass at the new length',
      'same tests, a second seed',
      'beyond training: YaRN when reading',
    ], 'check both ends'),
  },
  {
    short: 'A real recipe', chapter: 'concept', title: 'A worked case: the SmolLM3 stages',
    body: [
      `<p>Here is one real recipe as a table. It comes from the Hugging Face blog post on SmolLM3, a small open model, and not from the playbook used above. The post says: "${qt('bsTotal')}". Its three stages: "${qt('bsStage1')}", "${qt('bsStage2')}", "${qt('bsStage3')}". The post gives ${SMB.said}T in that line, while its stages end at ${sb.endT}T. We use the stage bounds. Our reading: the post does not say why they differ.</p>`,
      `<p>Then the long stage: "${qt('bsAfter')}" Setup of this measurement: SmolLM3, trained as the post describes. "${qt('bsLong')}" Our arithmetic: the two steps add up to ${sb.longB}B tokens, about ${pct(sb.longShare)} of the ${sb.endT}T before them. The post found no gain from adding special long data: "${qt('bsNoData')}" One more tool: "${qt('bsNoPE')}" NoPE means no position embedding: the rotary signal of lesson 2.11 is left off in those layers. At inference it reads further with YaRN: "${qt('bsYarn')}"</p>`,
      `<p>The last part is a warning about order. After the long stage, SmolLM3 had a reasoning stage: "${qt('bsReason')}". Later the authors report: "${qt('bsDrop')}" They repaired it by merging models (lesson 8.23): "${qt('bsMerge')}" Our reading: a later stage can undo an earlier gain, so run the long-context test after every stage, not only after the one meant to raise it. The post's first RoPE base is printed differently from the playbook's (see the step before); we quote each as printed.</p>`,
    ],
    callout: { kind: 'insight', text: 'In a real recipe, the stage order matters: a later stage can cost what an earlier one gained.' },
    changes: [['+', 'one real recipe, stage by stage']], metrics: chips('a small open model', 'a short late stage', 'one repair by merging'),
    scene: () => tableCard('SmolLM3 pre-training stages (blog post)', [['stage', 14, 'start'], ['tokens', 190, 'end'], ['web, code, math, % of tokens', 406, 'end']],
      SMB.stages.map((x) => [x.name, `${x.fromT}T to ${x.toT}T`, `${x.web} / ${x.code} / ${x.math}`]), 'the mix shifts to code and math', 2),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The late stages, in order',
    body: [
      `<p>Put together: the first stage uses the plentiful mix at a short length. Then better data enters, and the learning rate falls to near zero over a final stretch. Then, last and short, the length climbs in steps, with short documents kept in, the RoPE base raised and checks between steps.</p>`,
      `<p>What each part buys, by our toy and our arithmetic: placing clean data last took the typical error from ${f3(t.wsd.rms)} to ${f3(t.last.rms)}; the long stage costs ${times(c.long.ratio)} per token at ${fmtInt(LEN.long)}, so it is kept short. What the Llama report shows: gains on a small model, little on the largest. Among the sources we saved, none compares one fixed mix with staging, so we do not claim a size.</p>`,
      `<p>Next: how to find test questions that leaked into training data (lesson 2.21).</p>`,
    ],
    callout: { kind: 'tip', text: 'Late stages: best data with the falling rate, then long rows in steps, with checks.' },
    changes: [['+', 'best data, then length, then checks']], metrics: chips('the end of the run', 'a small share of tokens', 'a tuned base model'),
    scene: () => textCard('Mid-training in order', [
      'base stage: plentiful data, short rows',
      'better data enters as the rate falls',
      'long rows, in steps, short text kept',
      'checks between the steps',
    ], 'late stages in order'),
  },
];

export const lesson = {
  id: 't2-mid-training', number: '2.20', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Mid-training',
  summary: 'Why labs change the data mix late in a run, lower the learning rate on their best data, and add a short long-context stage at the end, with a one-number toy and the per-token cost for Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.21 Is the benchmark score real?', nextHref: '#/2.21/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the last data seen weigh the most', step: 3 },
    { text: 'What annealing is and what enters with it', step: 5 },
    { text: 'Why long context comes last, and its cost', step: 7 },
    { text: 'How the long stage is run and checked', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-mid-training.py', import.meta.url), `The cost of one token of Qwen3-8B at three lengths, then the one-number toy: the same ${fmtInt(TOY.bSteps)} clean samples placed first, spread out or last. Change the learning rate, the decay length or where the clean samples sit and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-mid-training/math.js'),
  },
};
