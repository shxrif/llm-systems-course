// Lesson 9.12a: crosscoders and model diffing. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-crosscoders-diffing.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, EXPR, SOURCES, CHECKED, WORK, DEEPER, FEATS, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const q = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const row = (r, name) => r.rows.find((x) => x.name === name);
const A = (r) => row(r, 'A'), B = (r) => row(r, 'B'), C = (r) => row(r, 'C'), Dd = (r) => row(r, 'D');
const sharedWord = { 'chat-only': 'chat-only', 'base-only': 'base-only', shared: 'shared' };

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Base and chat: what did the tuning add?',
    body: [
      `<p>A <b>chat model</b> starts as a <b>base model</b> and is then fine-tuned (trained further, here on conversations). You may want to know what that tuning added, in the model's own features (lesson 9.12). Minder and colleagues (the Minder paper, listed under Sources) give the reason it may be easier than studying a whole model: "${q('minFine')}"</p>`,
      `<p>One route: train a sparse autoencoder (SAE) on the base model and another on the chat model, then compare. The two dictionaries come out in different orders with different latents (a latent is one learned direction with its own on/off score), so you must pair them up first. A second route that Lindsey and colleagues mention: apply the base model's SAE to the chat model's activations, since "${q('ccKissane')}"</p>`,
      `<p>A <b>crosscoder</b> is a third route: one dictionary that reads and writes both models at once, so latent number seven means the same slot in both. We follow a toy: two tiny models, four features, one crosscoder. The question is which features are new in the chat model, which were dropped, which are shared, and how far that answer can be trusted.</p>`,
    ],
    callout: { kind: 'insight', text: 'Two separate dictionaries need pairing. One shared dictionary gives a number per latent to compare.' },
    changes: [['+', 'one dictionary for two models']], metrics: chips('two models', 'one training run', 'a diff per latent'),
    scene: () => textCard('Base model against chat model', [
      'SAE per model: pair the latents by hand',
      'base SAE on the chat model: reuse it',
      'crosscoder: one dictionary, both models',
      'the toy: four features to find',
    ], 'one shared dictionary'),
  },
  {
    short: 'One encoder', chapter: 'concept', title: 'One encoder, two decoders',
    body: [
      `<p>Run the same text through both models and take the activations of the same layer, one vector from each. The crosscoder encodes the pair into one set of scores and decodes it back into two vectors: ${raw(FORMULA.enc)}, then ${raw(FORMULA.dec)}. The note by Mishra-Sharma and colleagues puts it so: "${q('updSingle')}" Lindsey and colleagues add: "${q('ccDiff')}"</p>`,
      `<p>So each latent has one score and <b>two decoder arrows</b>, one for each model. The two arrows are the whole diff: how long each is, and where each points. In this lesson "base" and "chat" are our toy's two models, with ${s.dim} neurons each.</p>`,
      `<p>The toy has ${s.features} features, each on with chance ${pct(s.p, 0)} in a sample, and both models see the same on and off pattern. The table gives each feature's size in each model. Feature A is in both but points a different way in the chat model. B is new in chat. C is in both, weak in base. D is dropped in chat. We know the answer, so we can check the crosscoder against it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Shared score, separate decoders. Everything in a diff comes from comparing the two decoders of one latent.' },
    changes: [['+', 'one score, two decoder arrows']], metrics: chips('one layer, two models', `${s.latents} latents (toy)`, 'two arrows per latent'),
    scene: () => tableCard('True size of each feature (toy)', [['feature', 14, 'start'], ['in base', 250, 'end'], ['in chat', 406, 'end']],
      FEATS.map((f) => [f.name, f2(f.base), f2(f.chat)]), 'the answer is known'),
  },
  {
    short: 'The penalty', chapter: 'concept', title: 'The penalty adds up both decoders',
    body: [
      `<p>Training is the SAE recipe of lesson 9.12 with two rebuild errors: ${raw(FORMULA.loss)}. Lindsey and colleagues describe the penalty as "${q('ccL1')}", and the later note explains what it does: "${q('updExcl')}"</p>`,
      `<p>Our reading: a latent that only one model needs can zero the other decoder and pay for half as much. A latent both models need pays for both arrows but also helps rebuild both. The penalty is the lever behind everything in this lesson, including the failures later on.</p>`,
      `<p>Our toy trains by plain gradient descent for ${s.steps} steps on ${s.samples} samples, seeded, in this page and in the code cell, which print the same numbers. Each model has ${s.dim} neurons and the crosscoder has ${s.latents} latents, one per feature, so it has no spare latent. We run it at two penalty weights, λ = ${s.lamLow} and λ = ${s.lamHigh}.</p>`,
    ],
    callout: { kind: 'insight', text: 'The penalty weighs a latent by both decoder lengths, so a one-model latent is cheaper.' },
    changes: [['+', 'one penalty weight, λ']], metrics: chips('training loss', 'one weight to choose', 'one-model latents'),
    scene: () => textCard('What the loss wants', [
      'rebuild the base activations',
      'rebuild the chat activations',
      'few latents on, small decoders',
      'a one-model latent pays half',
    ], 'sum of both decoders'),
  },
  {
    short: 'Chat share', chapter: 'concept', title: 'Reading the diff: the chat share',
    body: [
      `<p>For each latent, compare the lengths of its two decoder arrows: ${raw(FORMULA.share)}. A share near ${f2(s.half)} means both models use the latent about equally. Near one, only the chat decoder is long: a <b>chat-only</b> latent. Near zero: <b>base-only</b>. Our cut-offs, chosen by us: chat-only from ${f2(s.chatCut)}, base-only up to ${f2(s.baseCut)}.</p>`,
      `<p>Lindsey and colleagues trained a crosscoder on a middle layer of Claude 3 Sonnet and the base model it was tuned from, and report that "${q('ccThree')}". Their count: "${q('ccNumbers')}" That is ${pct(s.sonnet.shareLow, 1)} to ${pct(s.sonnet.shareHigh, 1)} of the features for each side (our arithmetic), so model-specific features are a small share. They add: "${q('ccCherry')}" The examples they show were picked.</p>`,
      `<p>In our toy at λ = ${s.lamLow}, the crosscoder sorts the four features correctly: B is chat-only with share ${f2(B(s.low).share)}, D is base-only with ${f2(Dd(s.low).share)}, A is shared at ${f2(A(s.low).share)}, and C, which is weak in base, is shared at ${f2(C(s.low).share)}.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${CMD.share}.` },
    changes: [['+', 'a share per latent']], metrics: chips('decoder lengths', 'one division', `B: ${f2(B(s.low).share)} chat share`),
    scene: () => tableCard(`Chat share, penalty ${s.lamLow} (toy)`, [['feature', 14, 'start'], ['share', 250, 'end'], ['called', 406, 'end']],
      s.low.rows.map((r) => [r.name, f2(r.share), r.kind]), `B is new in chat`, 1),
  },
  {
    short: 'Cosine', chapter: 'concept', title: 'Shared does not mean the same',
    body: [
      `<p>Equal lengths say both models use a latent; they do not say they use it the same way. For shared latents the two arrows can also be compared by angle. Lindsey and colleagues: "${q('ccAligned')}" Then: "${q('ccNegative')}" The later note reads the low end as "${q('updUnaligned')}".</p>`,
      `<p>Our toy has one such case. Feature A has the same size in both models, so its chat share is ${f2(A(s.low).share)}. But in the chat model its direction is turned, and the two decoder arrows of its latent have cosine ${f2(A(s.low).cos)} (a cosine of one means the same direction, zero means at right angles). Feature C, which was not turned, has cosine ${f2(C(s.low).cos)}.</p>`,
      `<p>Lindsey and colleagues only suspect why such latents exist, and did not study it in depth: a feature the base model had, used in a new way. A cosine only means something when both arrows have real length, so we skip it for chat-only and base-only latents (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'Length tells you whether a model uses a latent. Angle tells you whether it uses it the same way.' },
    changes: [['+', 'cosine for shared latents']], metrics: chips('two decoder arrows', 'one cosine', `A: ${f2(A(s.low).cos)}, C: ${f2(C(s.low).cos)}`),
    scene: () => barsCard('Decoder cosine, shared latents (toy)', [
      { label: 'A, turned', v: Math.max(0.02, A(s.low).cos), text: f2(A(s.low).cos), color: COL.changed },
      { label: 'C, same way', v: C(s.low).cos, text: f2(C(s.low).cos), color: COL.hit },
    ], 'same size, new direction'),
  },
  {
    short: 'Shrinkage', chapter: 'concept', title: 'Failure one: complete shrinkage',
    body: [
      `<p>The Minder paper (Gemma 2 2B base and chat models) names two ways the penalty can fake a chat-only latent. The first: "${q('minShrink')}" This is the shrinkage of lesson 9.12, now with two decoders. Each unit of size costs λ, so a small contribution is cheaper to drop: ${raw(FORMULA.size)} (our arithmetic, for one feature on its own).</p>`,
      `<p>Take feature C: size ${f2(s.weak.size)} in the base model, ${f2(s.weak.chatSize)} in the chat model. At λ = ${s.lamLow} the base side settles at ${f2(s.predLow.base)} and the chat side at ${f2(s.predLow.chat)}. At λ = ${s.lamHigh} the base side falls to ${f2(s.predHigh.base)}. The trained crosscoder follows: C's chat share goes from ${f2(C(s.low).share)} to ${f2(C(s.high).share)}, and the crosscoder now calls it ${sharedWord[C(s.high).kind]}, although C is in the base activations all along. The true chat share of C is ${f2(s.trueShareC)}.</p>`,
      `<p>Nothing is wrong with the code. The sparsity rule itself decided that a faint base copy is not worth a decoder.</p>`,
    ],
    callout: { kind: 'warn', text: 'A chat-only label can come from the penalty, not from the model.' },
    changes: [['~', 'C: shared at a low penalty, chat-only at a high one']], metrics: chips('penalty on decoders', `C share ${f2(C(s.low).share)} to ${f2(C(s.high).share)}`, 'a false chat-only'),
    scene: () => tableCard('Feature C: chat share (toy)', [['setting', 14, 'start'], ['share', 250, 'end'], ['called', 406, 'end']], [
      ['true sizes', f2(s.trueShareC), 'shared'],
      [`penalty ${s.lamLow}`, f2(C(s.low).share), C(s.low).kind],
      [`penalty ${s.lamHigh}`, f2(C(s.high).share), C(s.high).kind],
    ], 'a weak copy vanishes', 2),
  },
  {
    short: 'Decoupling', chapter: 'concept', title: 'Failure two: latent decoupling',
    body: [
      `<p>The second: "${q('minDecouple')}" In plain words: the chat model has a feature G. The base model has the same information, but the crosscoder explains it with other latents' base decoders. The penalty has no reason to prefer one explanation, so it may give G a latent whose base decoder is empty. G then looks new even though the base model carries it.</p>`,
      `<p>Our toy has no such case, so we show no numbers for it; the paper's appendix builds an example. The paper's finding on real models: "${q('minGemma')}" and "${q('minMost')}" Its L1 crosscoder had ${s.minder.l1ChatOnly} chat-only latents, so the problem is not a corner case.</p>`,
      `<p>The two failures leave different traces. With shrinkage the base information sits in what the crosscoder fails to rebuild (the error). With decoupling it sits in what it does rebuild, through other latents. That difference lets the paper tell them apart.</p>`,
    ],
    callout: { kind: 'warn', text: 'Chat-only means "no base decoder". It does not mean "not in the base model".' },
    changes: [['~', 'chat-only latents may be decoupled']], metrics: chips('sparsity rule', `${s.minder.l1ChatOnly} chat-only (paper)`, 'most had issues'),
    scene: () => textCard('Two ways to fake a new feature', [
      'shrinkage: base decoder pushed to zero',
      '  the info lands in the rebuild error',
      'decoupling: other latents cover the base',
      '  the info lands in the base rebuild',
    ], 'two causes, one label'),
  },
  {
    short: 'The check', chapter: 'concept', title: 'A check: can the latent explain the base model?',
    body: [
      `<p>The paper's test, <b>Latent Scaling</b>, asks how well a supposedly chat-only latent explains the base model's activations, by finding the best scale for it. Its reading: "${q('minScale')}"</p>`,
      `<p>Our simplified version, in the toy: take the latent's chat-side contribution (its score times its chat decoder). Find the one number that scales it to best match the base activations, and the one that best matches the chat activations (least squares). ${raw(EXPR.scale)}. This is our own version of the idea, not the paper's formula.</p>`,
      `<p>At λ = ${s.lamHigh} the crosscoder calls both B and C chat-only. B's ratio is ${f3(B(s.high).ratio)}: nothing of B is in the base. C's ratio is ${f3(C(s.high).ratio)}, clearly above zero, and equal to its true size ratio (${f2(s.weak.size)} ÷ ${f2(s.weak.chatSize)}). The check does not remove the label; it shows that C is present, only weaker.</p>`,
    ],
    callout: { kind: 'tip', text: 'For every chat-only latent, ask how much of it the base activations contain.' },
    changes: [['+', 'a scale ratio per chat-only latent']], metrics: chips('base activations', 'one least-squares fit', `B ${f3(B(s.high).ratio)}, C ${f3(C(s.high).ratio)}`),
    scene: () => barsCard(`Scale ratio, penalty ${s.lamHigh} (toy)`, [
      { label: 'B, new', v: Math.max(0.01, B(s.high).ratio), text: f3(B(s.high).ratio), color: COL.hit },
      { label: 'C, weak', v: C(s.high).ratio, text: f3(C(s.high).ratio), color: COL.changed },
    ], 'C is in the base'),
  },
  {
    short: 'Other rules', chapter: 'concept', title: 'Change the sparsity rule',
    body: [
      `<p>The Minder paper's fix is to drop the decoder-norm penalty. A <b>top-k</b> rule keeps only the strongest scores and zeroes the rest; for their BatchTopK version the paper says "${q('minTopK')}" Their claim: "${q('minAbs')}" Their test models are Gemma 2 2B base and chat. No norm is penalised, so nothing pushes a faint base decoder to zero.</p>`,
      `<p>We tried the same idea on the toy: no penalty, only the strongest scores kept on in each batch, an average of ${s.topk} per sample. C's chat share is now ${f2(s.cTop.share)}, near its true ${f2(s.trueShareC)}, and the crosscoder calls it ${sharedWord[s.cTop.kind]}. B stays chat-only. The counts of chat-only latents: ${s.countsLow.chat} at penalty ${s.lamLow}, ${s.countsHigh.chat} at penalty ${s.lamHigh}, ${s.countsTop.chat} with top-k. In our toy this is consistent with the penalty being the cause (our reading); it does not show that top-k removes decoupling.</p>`,
      `<p>The Anthropic note tries another change: reserve a small block of shared latents with a lighter penalty, so ordinary latents are not crowded by shared content. In their words, "${q('updDesignate')}" (${pct(s.designated.share)} of the latents), with a penalty ${s.designated.low} to ${s.designated.high} times the baseline. The note says this gives exclusive features with densities similar to those of shared features. These are two fixes from two teams on different models, not a ranking.</p>`,
    ],
    callout: { kind: 'insight', text: 'If the penalty makes the artifact, change the penalty and see whether the label survives.' },
    changes: [['-', `chat-only latents: ${s.countsHigh.chat} to ${s.countsTop.chat} in the toy`]], metrics: chips('sparsity rule', 'a second training run', `C share ${f2(s.cTop.share)}`),
    scene: () => tableCard('Feature C under three rules (toy)', [['rule', 14, 'start'], ['C share', 250, 'end'], ['chat-only', 406, 'end']], [
      [`penalty ${s.lamLow}`, f2(C(s.low).share), String(s.countsLow.chat)],
      [`penalty ${s.lamHigh}`, f2(C(s.high).share), String(s.countsHigh.chat)],
      ['top-k', f2(s.cTop.share), String(s.countsTop.chat)],
    ], 'rule changes the label', 1),
  },
  {
    short: 'What is missed', chapter: 'concept', title: 'What a diff still misses',
    body: [
      `<p>Even a clean diff has limits. Minder and colleagues list them: "${q('minNew')}" On the error each crosscoder leaves unexplained, they write: "${q('minErr')}" Their experiments cover small models: "${q('minSmall')}" They also report: "${q('minTemplate')}" Our reading: many "chat features" may be about the special tokens that mark who is speaking, not about new knowledge.</p>`,
      `<p>Exclusive features are also hard to read. The Anthropic note finds "${q('updPoly')}" and offers a toy explanation: "${q('updCompete')}" The first crosscoder note adds: "${q('ccMajority')}"</p>`,
      `<p>And finding is not explaining. The follow-up note says that "${q('updOpen')}" remains open. Both notes call themselves preliminary: "${q('updPrelim')}" A latent is a suspect until a patching or steering test (the lessons on patching and on steering) shows the model uses it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A feature that differs in the dictionary has not yet been shown to differ in what the model does.' },
    changes: [['-', 'claims that outrun the evidence']], metrics: chips('after all checks', `${s.minder.templatePct}% on template tokens`, 'new or shifted?'),
    scene: () => textCard('What stays open', [
      'new feature, or an old one that moved',
      'information left in the error term',
      `${s.minder.templatePct}% of chat-only latents on template tokens`,
      'dense, hard-to-read exclusive latents',
      'no proof the model uses the latent',
    ], 'a diff is a list of suspects'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'How to read a crosscoder diff',
    body: [
      `<p>What it gives: one dictionary for two models, with a length and an angle per latent, so you can list candidates for what tuning added, dropped or changed. In the toy it found B and D and the turn of A. What it does not give: proof that a chat-only latent is new, that it is the whole difference, or that the model uses it.</p>`,
      `<p>Five steps from the toy, each tied to a failure above: write down the setup and the sparsity rule; ask of every chat-only latent how much of it the base model contains; rerun with a different rule; look at the tokens it fires on; then patch or steer before you claim a cause.</p>`,
      `<p>Next: ablations, and why the value you replace with changes the answer (lesson 9.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'A crosscoder diff is a lead list. Each lead needs a base-model check and a cause test.' },
    changes: [['+', 'five checks before you name a new feature']], metrics: chips('any crosscoder diff', 'five checks', 'a lead, not a result'),
    scene: () => textCard('Before you call a latent new', [
      'which models, layer, sparsity rule',
      'how much of it is in the base model',
      'does it survive another sparsity rule',
      'which tokens does it fire on',
      'does patching it move the behaviour',
    ], 'check, then claim'),
  },
];

export const lesson = {
  id: 't9-crosscoders-diffing', number: '9.12a', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Crosscoders and model diffing',
  summary: 'How one sparse dictionary over a base and a chat model lists features that changed, shown on a toy you can run, and two ways the training penalty can fake a new feature.',
  minutes: 13, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '9.13 Ablations', nextHref: '#/9.13/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a crosscoder shares between two models', step: 2 },
    { text: 'How to read a diff: chat share and angle', step: 4 },
    { text: 'Shrinkage and decoupling: false chat-only latents', step: 6 },
    { text: 'The checks, and what a diff still misses', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-crosscoders-diffing.py', import.meta.url), 'The toy crosscoder: a base and a chat model, four features, trained at two penalty weights and with a top-k rule, with the scale check and the by-hand shrinkage. Change the penalty, the steps or the seeds and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-crosscoders-diffing/math.js'),
  },
};
