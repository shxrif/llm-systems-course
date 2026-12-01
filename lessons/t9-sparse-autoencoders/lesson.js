// Lesson 9.12: sparse autoencoders. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-sparse-autoencoders.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, EXPR, SOURCES, CHECKED, WORK, DEEPER, SHRINK_PAPER, TRUE, fmtInt, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const q = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const signed = (v) => f2(v).replace('-', '−');
const NAMES = ['A', 'B', 'C'];
const lam = (r) => `λ ${r.lam}`;
const worst = (r) => Math.min(...r.match);
const best3 = (r) => `${f3(r.match[0])}, ${f3(r.match[1])}, ${f3(r.match[2])}`;

const steps = [
  {
    short: 'The toy', chapter: 'problem', title: 'Three features in two neurons',
    body: [
      `<p>A layer has ${s.neurons} neurons. Suppose the model keeps ${s.features} features there, each a direction (an arrow) in the plane of those ${s.neurons} neurons. Lesson 9.10 explained how that can work: features that are rarely on can share room. "${q('cunSparse')}"</p>`,
      `<p>The cost is that each neuron now answers to several features at once: lesson 9.11's polysemantic neurons. Our toy: three arrows spread evenly round the circle, each feature on with chance ${pct(s.p)} in a sample, always at size ${f2(s.one)}. The table shows how strongly each feature pushes each neuron.</p>`,
      `<p>Read the neuron "x" column: it ignores feature A, is pushed down by B and up by C. No neuron means one thing. The job of a <b>sparse autoencoder</b> (SAE) is to find the ${s.features} arrows from the data, without being told them.</p>`,
    ],
    callout: { kind: 'insight', text: 'Neurons are the axes a layer happens to use. Features are the directions the model actually uses.' },
    changes: [['+', `${s.features} features, ${s.neurons} neurons`]], metrics: chips('one layer', `${s.features} features, ${s.neurons} neurons`, 'every neuron mixes'),
    scene: () => tableCard('Push of each feature on each neuron', [['feature', 14, 'start'], ['neuron x', 250, 'end'], ['neuron y', 406, 'end']],
      NAMES.map((n, i) => [n, signed(TRUE[i][0]), signed(TRUE[i][1])]), 'every neuron mixes'),
  },
  {
    short: 'Dictionary', chapter: 'concept', title: 'The dictionary idea: encode, clip, decode',
    body: [
      `<p>An SAE treats each activation x as a short sum of directions from a <b>dictionary</b> (a list of arrows): x is close to the sum of a few arrows, each scaled by a size. It is a small network in three moves. The <b>encoder</b> scores how much each dictionary entry is on: ${raw(FORMULA.enc)}. The ReLU sets negative scores to zero. The <b>decoder</b> adds up the chosen arrows: ${raw(FORMULA.dec)}.</p>`,
      `<p>One entry is called a <b>latent</b>: its score is how on it is, and its decoder column is its direction. An SAE is <b>overcomplete</b>: more latents than neurons, so the arrows are free to point anywhere, not only along the ${s.neurons} neuron axes. Our toy first uses ${s.features} latents; later ${s.wide}.</p>`,
      `<p>Cunningham and colleagues' paper (a small language model; they work on its residual stream, the running sum of layer outputs that each layer reads and adds to) states the aim: "${q('cunLearn')}" Note the last part: that score is automatic, not proof that a human or the model agrees.</p>`,
    ],
    callout: { kind: 'tip', text: 'Latent = one hidden unit of the SAE. Its decoder column is the arrow it claims to have found.' },
    changes: [['+', 'more latents than neurons']], metrics: chips('a layer\'s activations', `${s.features} latents (toy)`, 'arrows + sizes'),
    scene: () => textCard('A sparse autoencoder', [
      'x: the layer\'s activation',
      'encode: score every latent',
      'ReLU: negative scores become zero',
      'decode: add up the chosen arrows',
      'compare the sum with x',
    ], 'encode, clip, decode'),
  },
  {
    short: 'Two pulls', chapter: 'concept', title: 'Two pulls: copy it exactly, but use few latents',
    body: [
      `<p>Training minimises one number per sample: ${raw(CMD.loss)}. The first part is the <b>rebuild error</b>: how far the sum is from x. The second is a penalty on the total size of the scores (an "L1 penalty": a sum of absolute values; here the scores are never negative). The weight λ sets how much the penalty counts.</p>`,
      `<p>One more rule keeps the penalty honest: every decoder arrow is kept at length one. Without it, the network could shrink every score and lengthen the arrows, and pay no penalty (our arithmetic: the product is what rebuilds x).</p>`,
      `<p>Our toy: ${fmtInt(s.samples)} samples, each of the ${s.features} features on with chance ${pct(s.p)}, so about ${f2(s.expectActive)} features are on per sample. Training is plain gradient descent for ${fmtInt(s.steps)} steps, seeded, in this page and in the code cell, which print the same numbers. No library, no GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Rebuild error says "copy x". The penalty says "use as few latents, and as little of them, as you can".' },
    changes: [['+', 'one penalty weight, λ']], metrics: chips('training loss', 'one weight to choose', 'error against sparsity'),
    scene: () => textCard('What each part of the loss wants', [
      'rebuild error: copy x exactly',
      'penalty: most latents at zero',
      'λ: how much the penalty counts',
      'arrows kept at length one',
    ], 'copy, but sparsely'),
  },
  {
    short: 'Pulled apart', chapter: 'concept', title: 'Train it: the penalty pulls the features apart',
    body: [
      `<p>With ${s.features} latents, we train at four penalty weights and ask, for each true arrow, how close the nearest latent arrow is. The "match" is the dot product of two length-one arrows: ${f2(s.one)} means the same direction. Matches for features A, B, C:</p>`,
      `<p>No penalty (λ ${s.plain.lam}): ${best3(s.plain)}. The error is nearly zero but ${f2(s.plain.active)} latents are on per sample, and every latent is a blend. Small penalty (λ ${s.good.lam}) and medium (λ ${s.mid.lam}): ${best3(s.good)}, the three arrows found, with ${f2(s.good.active)} latents on per sample, close to the ${f2(s.expectActive)} features really on.</p>`,
      `<p>Our reading: with no cost for being dense, the rebuild alone accepts any ${s.features} latents that span the plane, so they come out as blends. The penalty makes the cheapest way to rebuild a sample "turn on the few arrows that were really on". That is a statement about this toy, where the features are sparse; the dictionary paper states the same aim for real activations.</p>`,
    ],
    callout: { kind: 'insight', text: 'In the toy, a moderate penalty recovers all three arrows exactly; none and too much both fail.' },
    changes: [['+', `all ${s.features} arrows found at λ ${s.good.lam}`]], metrics: chips('toy, trained', `λ ${s.good.lam} to ${s.mid.lam}`, `match ${f3(worst(s.good))}`),
    scene: () => barsCard('Worst match among the arrows', [s.plain, s.good, s.mid, s.strong].map((r) => ({ label: lam(r), v: worst(r), text: f3(worst(r)), color: worst(r) > 0.99 ? COL.hit : COL.changed })), 'moderate penalty'),
  },
  {
    short: 'Trade-off', chapter: 'concept', title: 'The trade-off you tune: error against sparsity',
    body: [
      `<p>A bigger λ buys sparser codes and pays in rebuild error. In the toy, the mean squared error per sample is ${f3(s.plain.mse)} with no penalty, ${f3(s.good.mse)} at λ ${s.good.lam}, ${f3(s.mid.mse)} at λ ${s.mid.lam} and ${f3(s.strong.mse)} at λ ${s.strong.lam}. The mean number of latents on per sample falls from ${f2(s.plain.active)} to ${f2(s.good.active)}, then barely moves.</p>`,
      `<p>Real SAE work reports the same two axes: how many latents are on (called L0) and how much of the model's behaviour the rebuild keeps. The Gated SAE paper draws them as Pareto frontiers (loss recovered against L0): each design is a curve, and a better design moves the whole curve.</p>`,
      `<p>Where to stop is not a fact about the data; it is a choice. The toy's last row, λ ${s.strong.lam}, has fewer latents on than the truth and a large error: it is already throwing information away. The next steps show how.</p>`,
    ],
    callout: { kind: 'warn', text: 'There is no free setting. Every λ trades rebuild error for sparsity; check both, never one.' },
    changes: [['~', 'error up as λ goes up']], metrics: chips('training choice', `error ${f3(s.strong.mse)} at λ ${s.strong.lam}`, 'a curve, not a point'),
    scene: () => tableCard('Toy, three latents', [['penalty', 14, 'start'], ['error', 250, 'end'], ['on per sample', 406, 'end']],
      s.sweep.map((r) => [lam(r), f3(r.mse), f2(r.active)]), 'error against sparsity', 2),
  },
  {
    short: 'Shrinkage', chapter: 'concept', title: 'The penalty shrinks what it finds',
    body: [
      `<p>The penalty charges for size, so the SAE sometimes under-reports it. One feature of size ${f2(s.one)} is on. Give its latent size a. ${raw(EXPR.derive)}, so ${raw(FORMULA.best)} (our arithmetic, for one isolated feature). The Gated SAE paper: "${q('gatBias')}" Its one-feature example "${q('gatHalf')}" which is the same effect (the paper's coefficient is not in our saved text).</p>`,
      `<p>In our toy, a feature that is on alone gets latent size about ${f2(s.shrinkMid)} at λ ${s.mid.lam} (formula: ${f2(s.formula[1].best)}) and about ${f2(s.shrinkStrong)} at λ ${s.strong.lam} (formula: ${f2(s.formula[2].best)}). At λ ${s.good.lam} the toy shows none (${f2(s.good.alone[0])}); the formula is a guide, since the toy has overlaps and a learned offset.</p>`,
      `<p>At λ ${s.strong.lam} something worse happens too: feature B is lost (match ${f3(s.strong.match[1])}, size ${f2(s.strong.alone[1])}). Its latent decided that being on costs more than it earns. Fixes in the papers. Gated SAEs say: "${q('gatSeparate')}" so the penalty touches only the first. A top-k rule (keep only the k biggest scores) is the other: "${q('gaoTopK')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Activations in an SAE can read smaller than the real ones. Compare sizes, not only which latents fire.' },
    changes: [['-', 'sizes read low']], metrics: chips('every active latent', `${f2(s.shrinkStrong)} of ${f2(s.one)} at λ ${s.strong.lam}`, 'a lost feature'),
    scene: () => barsCard('Size of a feature that is on alone', [
      { label: 'true size', v: s.one, text: f2(s.one), color: COL.own },
      { label: `λ ${s.mid.lam}, toy`, v: s.shrinkMid, text: f2(s.shrinkMid), color: COL.mixed },
      { label: `λ ${s.strong.lam}, toy`, v: s.shrinkStrong, text: f2(s.shrinkStrong), color: COL.changed },
      { label: `λ ${s.strong.lam}, formula`, v: s.formula[2].best, text: f2(s.formula[2].best), color: COL.hit },
    ], 'read low'),
  },
  {
    short: 'Dead latents', chapter: 'concept', title: 'Latents that never fire',
    body: [
      `<p>Give the toy ${s.wide} latents. At λ ${s.wideMid.lam} all fire sometimes, but the extras do not each take a feature: latents near arrow A: ${s.wideMid.near[0]}, near B: ${s.wideMid.near[1]}, near C: ${s.wideMid.near[2]}. At λ ${s.wideStrong.lam}, ${s.wideStrong.dead} of ${s.wide} never fire on any sample. A latent that has been pushed below zero for every input gets no gradient and cannot come back (our reading of the training rule above: the update only touches a latent while its score is above zero).</p>`,
      `<p>At scale this is large. Gao and colleagues: "${q('gaoDead')}" They cite a run of "${q('gaoAlive')}", which is ${fmtInt(s.dead.deadM)} million, or ${pct(s.dead.deadShare)}, dead (our arithmetic), and report "${q('gaoNinety')}" without fixes.</p>`,
      `<p>So the size of a dictionary is not the count of features you get. Count the latents that actually fire, and look at how many point the same way.</p>`,
    ],
    callout: { kind: 'tip', text: 'Always report the number of dead latents next to the dictionary size.' },
    changes: [['-', 'wasted latents']], metrics: chips('wide dictionaries', `${s.wideStrong.dead} of ${s.wide} dead (toy)`, 'less than the size'),
    scene: () => tableCard('Latents that never fire', [['dictionary', 14, 'start'], ['dead', 406, 'end']], [
      [`toy, ${s.wide} latents, λ ${s.wideMid.lam}`, `${s.wideMid.dead} of ${s.wide}`],
      [`toy, ${s.wide} latents, λ ${s.wideStrong.lam}`, `${s.wideStrong.dead} of ${s.wide}`],
      ['one run (Templeton)', pct(s.dead.deadShare)],
    ], 'many latents never fire', 1),
  },
  {
    short: 'Absorption', chapter: 'concept', title: 'Splitting and absorption',
    body: [
      `<p>Two more failures show up when features are related. <b>Splitting</b>: "${q('chaSplit')}" Our toy showed a mild version, with extra latents crowded near one arrow. <b>Absorption</b> is sneakier. Take B that only ever appears with A (say "is a dog" and "is an animal"). Our hand-built example, not trained: A is on with chance ${pct(s.hier.pa)}, and B is on in ${pct(s.hier.pb)} of those samples.</p>`,
      `<p>Two latents, A and B: when B is on, both fire, total size ${f2(s.hier.both)}. But one latent along A+B costs only ${f3(s.hier.ab)}, because the arrows are not at right angles. Averaged over samples, the total activation is ${f3(s.hier.sep)} with two latents and ${f3(s.hier.mix)} with the merged one. The penalty prefers the merged dictionary, and then the "A" latent goes quiet whenever B is on: it fires on ${pct(s.hier.recall)} of the samples where A is on. (This assumes the encoder can tell the cases apart; a real one pays for that too.)</p>`,
      `<p>Chanin and colleagues: "${q('chaCoin')}" and they warn that "${q('chaRobust')}" The latent labelled A is still right when it fires; it just does not fire when it should.</p>`,
    ],
    callout: { kind: 'warn', text: 'A latent with a clean label can still miss many of the cases it is named for.' },
    changes: [['-', 'a latent that goes quiet']], metrics: chips('related features', `${f3(s.hier.mix)} against ${f3(s.hier.sep)}`, `A fires ${pct(s.hier.recall)}`),
    scene: () => tableCard('B always comes with A (hand-built)', [['dictionary', 14, 'start'], ['total on', 250, 'end'], ['A fires', 406, 'end']], [
      ['A and B latents', f3(s.hier.sep), pct(s.one)],
      ['A+B merged', f3(s.hier.mix), pct(s.hier.recall)],
    ], 'cheaper, but it hides A', 1),
  },
  {
    short: 'Leftover', chapter: 'concept', title: 'The rebuild is not the model',
    body: [
      `<p>Even a good SAE leaves something out. The dictionary paper says so: "${q('cunRecon')}" It measured the cost: "${q('cunPpl')}" Perplexity is how surprised the model is by real text; lower is better. Setup: Pythia-70M, one layer, the Pile.</p>`,
      `<p>In our toy the same is visible as rebuild error, ${f3(s.mid.mse)} at λ ${s.mid.lam}. The number to watch in a real SAE is not the rebuild error alone but what happens to the model's output when the rebuild is put back in.</p>`,
      `<p>Last, a found feature is a claim about the model, not a fact. The top examples of a latent suggest a label; whether the model <i>uses</i> it is tested by changing it and watching the output (ablations, lesson 9.13; patching, lesson 9.14).</p>`,
    ],
    callout: { kind: 'insight', text: 'Interpretable is not the same as faithful. Check both: does the label fit, and does the model use it?' },
    changes: [['-', 'information lost in the rebuild']], metrics: chips('with the SAE put back', `${s.ppl.before} to ${s.ppl.after} (Pythia-70M)`, 'a gap to report'),
    scene: () => barsCard('Perplexity, Pythia-70M layer, the Pile', [
      { label: 'original', v: s.ppl.before, text: String(s.ppl.before), color: COL.own },
      { label: 'with SAE', v: s.ppl.after, text: String(s.ppl.after), color: COL.changed },
    ], 'the rebuild costs skill'),
  },
  {
    short: 'Baselines', chapter: 'concept', title: 'Beat the baseline: SAE, probe, difference-in-means',
    body: [
      `<p>An SAE is only worth its cost if it does a job better than something simpler. Two simple tools set the bar. A <b>linear probe</b> is a classifier that learns one direction in the layer to tell "concept present" from "absent". A <b>difference-in-means direction</b> is even plainer: average the activations on examples with the concept, average those without, and subtract. The paper describes it so: "${q('axDiff')}"</p>`,
      `<p>Setup one, AxBench: instruction-tuned Gemma models, with the public GemmaScope SAEs against these baselines, on two jobs. <b>Detection</b> asks whether a concept is in the text (scored by AUROC, the chance that a text with the concept scores above one without). <b>Steering</b> adds a direction to the layer to push the output toward a concept. The authors report: "${q('axDetect')}" On steering, they find SAEs fall behind both a learned steering direction (the paper's ReFT method) and difference-in-means. On the linear probe the paper says: "${q('axProbe')}"</p>`,
      `<p>Setup two, a team at Google DeepMind: spot harmful intent in user prompts, tested on data unlike the training data ("out of distribution"). Their summary: "${q('gdmNeg')}" Chat-tuned SAEs helped but not enough: "${q('gdmHalf')}" Their reason: "${q('gdmLoss')}"</p>`,
      `<p>Our reading: this does not say SAE features are useless. Both setups reward a supervised method that is told the target. An SAE is trained without labels, so it may lose on tasks where you already know what to look for. Where it might still earn its place is finding things you did not know to ask for, and that needs its own test. Before you use an SAE for a job, run the probe and the difference-in-means direction on the same job and report all three.</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask what a probe would score on the same task. If the SAE cannot beat it, say so.' },
    changes: [['+', 'two plain baselines to beat']], metrics: chips('same task, three tools', 'probe, mean difference', 'SAEs often lost'),
    scene: () => textCard('Three tools, one task', [
      'SAE latent picked for the concept',
      'linear probe: a learned direction',
      'difference-in-means: subtract two averages',
      'in both setups above, the plain tools did as well or better',
    ], 'run the baselines first'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to check when someone hands you an SAE',
    body: [
      `<p>What it gives: a list of sparse arrows, found without labels, that rebuild a layer's activations. In the toy, at a moderate penalty, the three arrows came back with a match of ${f3(worst(s.good))} at worst. What it does not give: a guarantee that each latent is one clean feature, that sizes are right, that all latents are alive, or that the model uses what the label says.</p>`,
      `<p>Four checks, each tied to a failure above: the size and kind of dictionary and penalty; how many latents never fire; whether activations read low; how much the model loses with the rebuild put back. Then test any feature you plan to name.</p>`,
      `<p>Next: ablations, and why the value you replace with changes the answer (lesson 9.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'An SAE is a lens with known flaws. Report the flaws next to the picture.' },
    changes: [['+', 'four checks before you trust a feature']], metrics: chips('any SAE', 'four checks', 'a lens, not the truth'),
    scene: () => textCard('Before you trust a latent', [
      'what layer, how many latents, which penalty',
      'how many latents never fire',
      'do the sizes read low',
      'how much does the model lose',
      'does ablating it change the output',
    ], 'check before you name'),
  },
];

export const lesson = {
  id: 't9-sparse-autoencoders', number: '9.12', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Sparse autoencoders',
  summary: 'How a sparse autoencoder pulls apart features that share neurons, shown on a toy you can run, and four ways it fails: shrinkage, dead latents, absorption and a lossy rebuild.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.13 Ablations', nextHref: '#/9.13/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What an SAE is: encode, clip, decode', step: 2 },
    { text: 'Why a sparsity penalty pulls features apart', step: 4 },
    { text: 'Shrinkage and dead latents', step: 7 },
    { text: 'Absorption and the lossy rebuild', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-sparse-autoencoders.py', import.meta.url), 'The toy sparse autoencoder: three features in two neurons, trained at four penalty weights, then twelve latents, the shrinkage formula and the hand-built hierarchy. Change the chance, the steps or the seeds and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-sparse-autoencoders/math.js'),
  },
};
