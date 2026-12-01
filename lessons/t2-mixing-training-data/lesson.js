// Lesson 2.19: mixing the training data. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-mixing-training-data.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, SMOL, EVAL, LLAMA, MUEN, DOREMI, TOY, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, f1, f2, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), S = SMOL;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'One budget', chapter: 'problem', title: 'A run has a token budget and many sources',
    body: [
      `<p>A language model reads a fixed number of <b>tokens</b> (pieces of text) in one training run. The text comes from several <b>sources</b>: web pages, code, maths, books, other languages. The question of this lesson: how many of the run's tokens should come from each?</p>`,
      `<p>Our running example is SmolLM2 (Allal et al.), because its paper writes the mix down. Its run read ${S.totalT}T tokens. The web pool was "${say('smolPool')}" The code pool, StarCoderData, had ${S.codeB}B tokens, and the maths pool, OpenWebMath (OWM), only ${S.owmB}B.</p>`,
      `<p>The pools differ by a factor of tens to hundreds, so a run that took tokens in proportion to size would read almost no code and no maths. The mix is a choice.</p>`,
    ],
    callout: { kind: 'insight', text: 'The model learns what it reads. The mix decides what it reads, and how often.' },
    changes: [['+', 'a budget to split']], metrics: chips('before the run', 'a fixed token budget', 'a choice of shares'),
    scene: () => barsCard('Pool sizes, billions of tokens', [
      { label: 'web', v: S.webT * 1000, text: fmtInt(S.webT * 1000), color: COL.hit },
      { label: 'code', v: S.codeB, text: fmtInt(S.codeB), color: COL.mixed },
      { label: 'maths (OWM)', v: S.owmB, text: fmtInt(S.owmB), color: COL.changed },
    ], 'sizes differ a lot'),
  },
  {
    short: 'Weights', chapter: 'concept', title: 'A mix is a set of weights',
    body: [
      `<p>A <b>weight</b> is the share of the run's tokens that comes from one source. The weights add up to one hundred percent. Llama 3's authors report theirs this way: "${say('llamaMix')}"</p>`,
      `<p>On their ${LLAMA.tokensT}T-token run (the paper says: "${say('llamaTokens')}") that is, by our arithmetic: ${s.llama.map((l) => `${l.name} ${f2(l.tokens)}T`).join(', ')}.</p>`,
      `<p>Compare a weight with the source's <b>natural share</b>, its size divided by all the pools. In our arithmetic over SmolLM2's web, code and OWM pools, code is ${pct(s.natCode, 1)} naturally and gets ${S.s1.code}% in the first stage: ${times(s.upCode1)} upsampling (${FORMULA.up}). OWM is ${pct(s.natOwm, 2)} naturally and gets ${S.s2.math}% in the second stage: ${times(s.upOwm)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Upsampling means a weight above the natural share. It is how small, useful sources get a voice.' },
    changes: [['+', 'one weight per source']], metrics: chips('data loader', `code ${times(s.upCode1)} upsampled`, 'a say for small ones'),
    scene: () => barsCard('Llama 3 mix, trillions of tokens', s.llama.map((l, i) => ({ label: l.name.split(' ')[0], v: l.tokens, text: `${f2(l.tokens)}T`, color: [COL.hit, COL.mixed, COL.own, COL.changed][i] })), 'weights times budget'),
  },
  {
    short: 'Epochs', chapter: 'concept', title: 'A small source is read many times',
    body: [
      `<p>An <b>epoch</b> is one full pass over a source. How often a source is read follows from its weight: ${FORMULA.epochs}. This is our arithmetic, not a number the paper prints for every source.</p>`,
      `<p>SmolLM2's code: in the first stage ${S.s1.code}% of ${S.stageT[0]}T tokens over ${S.codeB}B gives ${f2(s.code1)} reads; in the second stage ${S.s2.code}% of ${S.stageT[1]}T gives ${f2(s.code2)}; together ${f2(s.codeTotal)}. The authors say they "${say('smolCode')}" (${EXPR.codeClaim} = ${f2(s.claim)}).</p>`,
      `<p>The web pool is read about ${f2(s.web)} times in the first two stages. OWM is the extreme: ${S.s2.math}% of ${S.stageT[1]}T is ${fmtInt(s.owmTokens)}B tokens from a ${S.owmB}B pool, ${f2(s.owm)} reads.</p>`,
    ],
    callout: { kind: 'insight', text: 'Epochs are weight times budget over size. Small sources with big weights are read again and again.' },
    changes: [['~', 'big weight on a small pool means many reads']], metrics: chips('small sources', `OWM read ${f1(s.owm)} times`, 'a repeat count to watch'),
    scene: () => barsCard('Reads per source (our arithmetic)', [
      { label: 'web', v: s.web, text: f2(s.web), color: COL.hit },
      { label: 'code', v: s.codeTotal, text: f2(s.codeTotal), color: COL.mixed },
      { label: 'maths (OWM)', v: s.owm, text: f2(s.owm), color: COL.changed },
    ], 'small pools repeat'),
  },
  {
    short: 'Repeats', chapter: 'concept', title: 'How much do repeats cost?',
    body: [
      `<p>Muennighoff et al. ran many small and mid-size models (up to nine billion parameters, up to nine hundred billion tokens) on repeated data. Their result: "${say('muenFour')}" And the limit: "${say('muenZero')}"</p>`,
      `<p>Our reading: a few passes are nearly free, many passes are not. SmolLM2's code, at ${f2(s.codeTotal)} reads, sits at the edge of the tested range; the authors chose it on purpose, writing that the limit left "room for upsampling in later stages."</p>`,
    ],
    callout: { kind: 'warn', text: 'The tested range is small models and short runs. Do not read it as a law for every run.' },
    changes: [['+', 'repeats are cheap up to a point']], metrics: chips('repeated data', `up to ${MUEN.safeEpochs} epochs`, 'near-fresh value'),
    scene: () => textCard('What the paper found', [
      `up to ${MUEN.safeEpochs} epochs: negligible change in loss`,
      'more repeats: the extra compute helps less',
      'their setup: small models, short runs',
      'our code mix sits at the edge, maths past it',
    ], 'a few repeats are fine'),
  },
  {
    short: 'Value', chapter: 'concept', title: 'A repeated token is worth less than a fresh one',
    body: [
      `<p>The same paper fits a curve for the value of repeats. For a source read epochs times, each unique token is worth ${raw(FORMULA.eff)} fresh tokens (R is their fitted constant, ${MUEN.R}). In their words: "${say('muenNoMatter')}" a fixed number of fresh tokens.</p>`,
      `<p>Our arithmetic, using their curve (their setup, not ours): ${f2(s.effCode.epochs)} reads of the code pool are worth ${f2(s.effCode.eff)} fresh reads, ${pct(s.effCode.ratio, 0)}. ${f2(s.effOwm.epochs)} reads of OWM are worth ${f2(s.effOwm.eff)}, ${pct(s.effOwm.ratio, 0)}.</p>`,
      `<p>What SmolLM2 saw: after OWM entered the second stage, "${say('smolOwmNo')}" We do not claim the repeats caused that. Our reading: a ${S.owmB}B pool cannot carry a big maths weight, so the authors added bigger maths sets later.</p>`,
    ],
    callout: { kind: 'tip', text: 'Think in effective tokens: a repeated token buys less than a fresh one, and less the more you repeat.' },
    changes: [['-', 'value per repeated token']], metrics: chips('repeat value', `${pct(s.effOwm.ratio, 0)} at ${f1(s.effOwm.epochs)} reads`, 'by their fitted curve'),
    scene: () => tableCard('Reads against value (their curve)', [['source', 14, 'start'], ['reads', 250, 'end'], ['effective', 330, 'end'], ['share', 406, 'end']], [
      ['code', f2(s.effCode.epochs), f2(s.effCode.eff), pct(s.effCode.ratio, 0)],
      ['OWM', f2(s.effOwm.epochs), f2(s.effOwm.eff), pct(s.effOwm.ratio, 0)],
    ], 'repeats lose value', 1),
  },
  {
    short: 'Batches', chapter: 'concept', title: 'One batch does not match the mix',
    body: [
      `<p>The loader picks each row at random by weight. Over many rows the shares match; in one batch they do not. A seeded toy (ours, not a real loader): rows drawn with weights ${EXPR.mix} for web, code and math, ${TOY.batch} rows per batch, ${fmtInt(TOY.batches)} batches.</p>`,
      `<p>Over ${fmtInt(s.sim.rows)} rows the sampled shares were ${s.sim.shares.map((x) => pct(x, 2)).join(', ')}. But a batch has only ${f1(s.meanMath)} math rows on average, and the chance of none is ${EXPR.batch} = ${pct(s.zeroExact, 1)}. The seeded run gave ${pct(s.sim.zero, 1)} of batches with no math, and one batch with ${s.sim.most}.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rare source is missing from many batches. Judge the mix over many batches, not one.' },
    changes: [['~', 'right on average, noisy per batch']], metrics: chips('data loader', `${pct(s.sim.zero, 0)} lack math`, 'noise per step'),
    scene: () => barsCard('Sampled share of rows', TOY.names.map((n, i) => ({ label: n, v: s.sim.shares[i], text: pct(s.sim.shares[i], 2), color: [COL.hit, COL.mixed, COL.changed][i] })), 'the mix holds on average'),
  },
  {
    short: 'Finding it', chapter: 'concept', title: 'Finding weights: small runs predict big ones',
    body: [
      `<p>Nobody can try ten mixes at full size. Llama 3's authors: "${say('llamaScale')}" They also cut what the web has too much of: "${say('llamaDown')}"</p>`,
      `<p>Ye et al. go one step further: "${say('mixLaw')}" That means a formula fitted on small mixes that predicts the loss of unseen ones.</p>`,
      `<p>Our reading: in these cases the weights come from measured small runs, not from taste. The cost is those runs; the gain is that the large run is not the experiment.</p>`,
    ],
    callout: { kind: 'insight', text: 'Try mixes small, fit or compare, then spend the large run once.' },
    changes: [['+', 'weights from small runs']], metrics: chips('before the big run', 'several small runs', 'one chosen mix'),
    scene: () => textCard('From small runs to a large mix', [
      'train small models on candidate mixes',
      'compare them on your own evaluations',
      'predict or pick the best mix',
      'train the large model once on it',
    ], 'test small, spend once'),
  },
  {
    short: 'DoReMi', chapter: 'concept', title: 'DoReMi: let a small model pick the weights',
    body: [
      `<p>DoReMi automates the choice. Step one: "${say('doremiRef')}" Step two trains a small <b>proxy</b> model that keeps raising the weight of the domains (kinds of text, such as web or code) where it still lags the reference, "${say('doremiWorst')}". The paper's definition: "${say('doremiExcess')}"</p>`,
      `<p>Step three trains the big model on the resulting weights. The authors used the proxy "${say('doremiProxy')}"</p>`,
      `<p>Their result, on the Pile (the dataset they tested on) and their setup: "${say('doremiResult')}" (Few-shot means the model sees a few worked examples in its prompt.) We have not repeated it, and the Pile is not a modern mix; read it as one tested method.</p>`,
    ],
    callout: { kind: 'tip', text: 'DoReMi weights domains by how much headroom a small model still has, then reuses them at scale.' },
    changes: [['+', 'weights from a proxy model']], metrics: chips('proxy run', `${DOREMI.proxyM}M proxy model`, `${DOREMI.faster}x fewer steps`),
    scene: () => textCard('DoReMi in three steps', [
      'train a small reference model',
      'train a proxy that raises hard domains',
      'train the big model on those weights',
    ], 'excess loss sets weights'),
  },
  {
    short: 'Stages', chapter: 'concept', title: 'The mix changes during the run',
    body: [
      `<p>SmolLM2 did not keep one mix. The first stage: "${say('smolWeb')}" for web, code at ${S.s1.code}%, and "${say('smolNoMath')}" After it, "${say('smolPoor')}"</p>`,
      `<p>So the second stage: "${say('smolStage2')}" In the last stage: "${say('smolMath4')}" For the code, the paper expanded its Stack-Edu code set and says it "${say('smolStack')}" and "${say('smolRest')}"</p>`,
      `<p>The paper's table shows the effect on average scores, first stage to last: ${EVAL.map((e) => `${e.name} ${f2(e.v[0])} to ${f2(e.v[3])}`).join('; ')}. Our arithmetic: maths scores rose ${times(s.mathLast)}. The last stage also cut the learning rate (the size of each update step), so the mix is not the only change (lesson 2.20 takes this on).</p>`,
    ],
    callout: { kind: 'warn', text: 'The gain in the last stage mixes two changes, a new mix and a falling learning rate. Do not credit only the mix.' },
    changes: [['~', 'weights move toward maths and code']], metrics: chips('later stages', `maths ${times(s.mathLast)} higher`, 'with the mix and decay'),
    scene: () => tableCard('SmolLM2 mixes, percent of tokens', [['stage', 14, 'start'], ['web', 250, 'end'], ['code', 330, 'end'], ['math', 406, 'end']], [
      ['first', `${S.s1.web}%`, `${S.s1.code}%`, `${S.s1.math}%`],
      ['second', `${S.s2.web}%`, `${S.s2.code}%`, `${S.s2.math}%`],
      ['last', `${S.s4.web}%`, `${S.s4.code}%`, `${S.s4.math}%`],
    ], 'the mix moves', 2),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to set, and what to check',
    body: [
      `<p>Write the mix as weights. Compute reads per source with ${raw(FORMULA.epochs)}, and the upsampling with ${raw(FORMULA.up)}. Keep repeats near the tested range or price them with an effective-token curve.</p>`,
      `<p>Choose the weights by small runs, or let a proxy do it, and check the sampled shares over many batches, not one.</p>`,
      `<p>What we did not do: we trained nothing. The epoch and upsampling numbers are our arithmetic on the papers' pool sizes and shares; the effects are the papers' own, in their own setups. The web share in the first stage is the remainder after code and maths (our arithmetic). The third stage, where the paper puts maths at about ${S.mathS3}%, is left out of our table. Next: mid-training (lesson 2.20).</p>`,
    ],
    callout: { kind: 'tip', text: 'Weights, reads, small runs, many-batch check: four lines you can write down before you launch.' },
    changes: [['+', 'a mix you can defend']], metrics: chips('before launch', 'four checks', 'a mix with reasons'),
    scene: () => textCard('Mixing, in order', [
      'write the weights per source',
      'compute reads per source',
      'pick weights by small runs',
      'check shares over many batches',
    ], 'weights, reads, tests'),
  },
];

export const lesson = {
  id: 't2-mixing-training-data', number: '2.19', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Mixing the training data',
  summary: `How a data mix is a set of weights, how weights set how often each source is read, what repeats cost, how batches stay noisy, and how labs choose weights by small runs, with SmolLM2 and Llama 3 as the worked examples.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.20 Mid-training', nextHref: '#/2.20/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a weight is and how upsampling works', step: 2 },
    { text: 'Reads per source from weight, budget and size', step: 3 },
    { text: 'What repeated data is worth', step: 5 },
    { text: 'How labs choose and change the mix', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-mixing-training-data.py', import.meta.url), 'Reads per source for the SmolLM2 mix, what a repeat is worth by the fitted curve, and a seeded sampler that shows how noisy one batch is. Change a weight or the batch size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-mixing-training-data/math.js'),
  },
};
