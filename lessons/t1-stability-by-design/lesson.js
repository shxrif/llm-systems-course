// Lesson 1.13: stability by design. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-stability-by-design.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SP, QK, QC, ZL, ED, QW, OLMO_Z,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, f4, f6, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), p = s.sp;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (guard, cost, effect) => ({ guard: metric(guard, 'the guard'), cost: metric(cost, 'what it costs'), effect: metric(effect, 'what it does') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const qkHi = s.qk[s.qk.length - 1], qkLo = s.qk[0], qkMid = s.qk[1];
const sign = (c) => (c < 0 ? `−${Math.abs(c)}` : String(c));

const steps = [
  {
    short: 'The spike', chapter: 'problem', title: 'The loss jumps and does not come back',
    body: [
      `<p>A long training run prints the training loss (how wrong the model is, lesson 1.1) at every step. Most of the time it drifts down. Sometimes it jumps up in a few steps: a <b>loss spike</b>. Some spikes heal by themselves. Some do not, and the run is lost.</p>`,
      `<p>The PaLM team reported it for their largest model: "${say('palmSpikes')}" That is one very large language model, and the report adds that the spikes came at irregular intervals and not in the smaller models.</p>`,
      `<p>This lesson is about the guards that teams build in <i>before</i> the run, so spikes are rarer, and about what to do when one comes anyway. We keep the small Adam toy of lesson 1.8 (four weights, seeded noise) for the spike demo, and add three tiny demos for the guards. They are ours; no real model was trained (no GPU here).</p>`,
    ],
    callout: { kind: 'insight', text: 'Stability work has two halves: guards you add before the run, and a plan for the spike that comes anyway.' },
    changes: [['+', 'guards before the run']], metrics: chips('guards, then a plan', 'setup before the run', 'fewer lost runs'),
    scene: () => textCard('Stability by design', [
      'before: guards in the recipe',
      'during: watch loss and gradient norm',
      'after a spike: clip, rewind, or change',
    ], 'guard, watch, recover'),
  },
  {
    short: 'Two kinds', chapter: 'concept', title: 'Recoverable and non-recoverable spikes',
    body: [
      `<p>The Smol Training Playbook (Hugging Face; small-model training, their SmolLM3 run) sorts spikes into two kinds. "${say('smolKinds')}" For the slow case: "${say('smolSlow')}"</p>`,
      `<p>The other kind: "${say('smolNon')}" and then "${say('smolMore')}"</p>`,
      `<p>Why does a spike come at all? Nobody has a full answer. PaLM ran a check: "${say('palmCombo')}" In their check they trained on the batches around a spike starting from a different, earlier checkpoint, and saw no spike. Our reading: a bad batch alone is not the whole story, so "just remove the bad data" is not a complete fix.</p>`,
    ],
    callout: { kind: 'insight', text: 'Read the recovery: if the loss comes back, keep going; if it does not, rewinding is not enough.' },
    changes: [['+', 'recoverable: keep going or rewind'], ['+', 'non-recoverable: change the setup']], metrics: chips('keep, rewind, change', 'watching the loss', 'a decision rule'),
    scene: () => textCard('What the playbook says', [
      'comes back fast: keep going',
      'comes back slowly: rewind, skip batches',
      'diverges or plateaus: change something',
    ], 'read the recovery'),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'Our toy: bad batches hit an Adam run',
    body: [
      `<p>The toy is lesson 1.8's: Adam (lesson 1.6) on four weights with different curvature, noise from a seeded generator, the warmup-stable-decay schedule, ${fmtInt(s.T)} steps, the mean over eight seeds. Then we add the bad batches: from step ${SP.at}, ${SP.len} batches arrive whose noise is ${fmtInt(SP.F)} times larger.</p>`,
      `<p>With nothing done, the mean loss peaks at ${f3(p.through.peak)} after the bad batches, and at the last steps it is ${f6(p.through.end)}, ${times(p.through.end / p.clean.end, 0)} the ${f6(p.clean.end)} of the same run without them. It has not come back within a factor of ${SP.back} of the clean run by the last step. This is our toy, one size of bad batch, not a measurement of a real model.</p>`,
      `<p>Next we add the guards one at a time, then return to this run and treat it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A few huge batches can leave a mark that lasts for the rest of the run.' },
    changes: [['+', `${SP.len} bad batches at step ${SP.at}`]], metrics: chips('bad batches', 'a ruined run', `end loss ${times(p.through.end / p.clean.end, 0)} worse`),
    scene: () => barsCard('End loss in our toy', [
      { label: 'clean run', v: p.clean.end, text: f4(p.clean.end), color: COL.hit },
      { label: 'bad batches', v: p.through.end, text: f4(p.through.end), color: COL.changed },
    ], 'untreated spike'),
  },
  {
    short: 'QK-norm', chapter: 'concept', title: 'Guard one: normalise the queries and keys',
    body: [
      `<p>Attention (lesson 2.4) scores every pair of positions with <b>query · key</b>: multiply two vectors entry by entry and add. In symbols: ${raw(FORMULA.logit)}. A softmax turns the scores into weights. If the query and key weights grow during training, the scores grow with both, and the softmax goes one-hot: one position gets nearly all the weight.</p>`,
      `<p>The vision-transformer paper (Dehghani et al., a model with billions of parameters) traced a divergence to exactly this: "${say('vitCause')}" Their fix: it "${say('vitFix')}" That is <b>QK-norm</b>. They show that "${say('vitGrow')}"</p>`,
      `<p>Our toy: ${QK.keys} keys and one query per trial, ${fmtInt(QW.headDim)} numbers each (Qwen3-8B's head size), ${fmtInt(QK.trials)} trials. Multiply every vector by ${qkMid.s} and the largest attention weight goes from ${f3(qkLo.plainMax)} to ${f3(qkMid.plainMax)}; by ${qkHi.s}, to ${f3(qkHi.plainMax)}, one-hot. If each vector is first divided by its own root-mean-square size (RMSNorm, lesson 1.10, without a learned gain: our simplification), the largest weight is ${f3(qkHi.normMax)} at every scale (our toy).</p>`,
    ],
    callout: { kind: 'insight', text: 'Normalising queries and keys makes the scores independent of how big the weights got.' },
    changes: [['+', 'scores cannot blow up with the weights']], metrics: chips('RMSNorm on q and k', 'two norms per layer', `${f3(qkHi.normMax)} at any scale`),
    scene: () => barsCard('Largest attention weight (toy)', [
      ...s.qk.map((r) => ({ label: `x${r.s} plain`, v: r.plainMax, text: f3(r.plainMax), color: r.plainMax > 0.5 ? COL.changed : COL.mixed })),
      { label: 'any, normed', v: qkHi.normMax, text: f3(qkHi.normMax), color: COL.hit },
    ], 'one-hot attention'),
  },
  {
    short: 'In Qwen3', chapter: 'concept', title: 'QK-norm in Qwen3-8B, and what it costs',
    body: [
      `<p>Qwen3 has it in code. In the saved Transformers attention module (v4.57.0): ${code('qwenQ')} and ${code('qwenK')}. They are applied right after the projections: ${code('qwenUse')} Our reading: each head's query and key vector of ${fmtInt(QW.headDim)} numbers is normalised before the scores are computed. The Qwen3-8B config gives ${fmtInt(QW.layers)} layers.</p>`,
      `<p>The cost, our arithmetic: ${EXPR.norm} extra weights (two norms per layer, one weight per head entry). The embedding table alone is ${EXPR.embed} (the config has separate input and output tables, so this is one of them). QK-norm adds almost nothing in memory; its cost is a little extra work per attention call.</p>`,
      `<p>The OLMo model report adopted the same guard: "${say('olmoQk')}" (OLMo; its own models, not Qwen3.)</p>`,
    ],
    callout: { kind: 'tip', text: 'QK-norm adds a tiny number of weights; the price is a small extra operation in every attention layer.' },
    changes: [['+', `${fmtInt(s.norms)} extra weights in Qwen3-8B`]], metrics: chips('q_norm, k_norm', `${fmtInt(s.norms)} weights`, 'bounded scores'),
    scene: () => tableCard('QK-norm weights in Qwen3-8B', T2, [
      ['head size', fmtInt(QW.headDim)],
      ['layers', fmtInt(QW.layers)],
      ['norm weights', fmtInt(s.norms)],
      ['one embedding table', fmtInt(s.embed)],
    ], 'tiny next to the model', 2),
  },
  {
    short: 'QK-clip', chapter: 'concept', title: 'QK-clip: when you cannot normalise, clip the weights',
    body: [
      `<p>QK-norm needs the query and key vectors to be there to divide. The Kimi K2 report (Kimi Team; a very large mixture-of-experts model) says it cannot use it: "${say('kimiNoQkNorm')}" (MLA, multi-head latent attention, is a design that stores a compressed key instead of the full one, to save memory.) Its instability came from the optimizer: "${say('kimiWhy')}" (Muon is a different optimizer from Adam; the report prefers it for using tokens well.)</p>`,
      `<p>A second tool exists, the logit soft-cap, but the report finds it too late: "${say('kimiSoft')}" So they act on the weights instead. <b>QK-clip</b>: "${say('kimiClip')}" For each head it takes the <b>max logit</b>, the largest score that head produced in the batch, and compares it with a limit the report calls tau. If the max logit is under tau, nothing happens. If it is over, the query and key weights of that head are scaled down. Of the clip step the report says: "${say('kimiNoChange')}" It is applied per head: "${say('kimiPerHead')}" because "${say('kimiSubset')}"</p>`,
      `<p>Our toy, one head at weights scaled by ${s.qc.scale}: the largest score, averaged over the trials, is ${f2(s.qc.S)}. With tau at ${QC.tau}, the factor gamma is tau divided by that score, ${f4(s.qc.gamma)}. Queries and keys are each scaled by the square root of gamma, ${f4(s.qc.each)} (the report's balancing choice of one half), so the score, which uses both, is scaled by gamma and lands on ${f2(s.qc.after)}. In code: ${raw(CMD.qclip)} (our arithmetic; the report's clip is applied after each optimizer update, ours is one step of it).</p>`,
      `<p>Our reading: QK-norm and QK-clip both stop the scores from running away, but at different places. QK-norm sits inside every forward pass and changes the model. QK-clip sits in the optimizer, does nothing while scores are small, and shrinks only the heads that grew too much. Qwen3 and OLMo, which we saved, use the first; the second is the report's own answer to a model where the first does not fit.</p>`,
    ],
    callout: { kind: 'insight', text: 'QK-norm divides the vectors inside every pass; QK-clip shrinks the weights of only the heads whose scores grew past a limit.' },
    changes: [['+', 'per-head weight clip after each update']], metrics: chips('max logit vs a limit', 'a check per head', 'scores at the limit'),
    scene: () => tableCard('QK-clip on one head (toy)', T2, [
      ['largest score', f2(s.qc.S)],
      ['limit', f2(QC.tau)],
      ['factor on q and k', f4(s.qc.each)],
      ['score after', f2(s.qc.after)],
    ], 'held at the limit', 3),
  },
  {
    short: 'Z-loss', chapter: 'concept', title: 'Guard two: z-loss keeps the output scores near zero',
    body: [
      `<p>At the end, the model gives one score (logit) per vocabulary token, and softmax turns them into probabilities by dividing by <b>Z</b>, the sum of the exponentiated scores. Add the same number to every score and nothing changes: the probabilities, and the cross-entropy loss (lesson 0.6), stay the same. So nothing in the plain loss stops all the scores from drifting.</p>`,
      `<p>Our toy shows it: ${s.z.length} shifts of ${s.z.map((r) => sign(r.c)).join(', ')} added to ${fmtInt(ZL.vocab)} scores all give cross-entropy ${f6(s.z[0].ce)}, while log Z (the log of that sum) moves from ${f2(s.z[0].logZ)} to ${f2(s.z[1].logZ)} and ${f2(s.z[2].logZ)}.</p>`,
      `<p>The fix, from PaLM: an extra loss term ${raw(FORMULA.z)}, with the weight ${ZL.lambda}. PaLM on the term: "${say('palmZ')}" It costs ${f6(s.z[1].pen)} at the shift of ${s.z[1].c} in our toy, and it pushes back (gradient ${f6(s.z[1].push)}, our arithmetic). In code: ${raw(CMD.zloss)}</p>`,
      `<p>Wortsman et al. (small models, large learning rates) reproduced the drift: "${say('wortDiverge')}" and report: "${say('wortFix')}" One catch: the OLMo report says it adds ${OLMO_Z.text} times log squared Z in its text, but its architecture table lists ${OLMO_Z.table}. We do not know which was used.</p>`,
    ],
    callout: { kind: 'insight', text: 'Cross-entropy cannot see a shift in all the scores; z-loss makes the shift cost something.' },
    changes: [['+', 'one extra loss term']], metrics: chips('z-loss term', 'one extra reduction', 'scores stay near zero'),
    scene: () => tableCard('Shift all scores (our toy)', [['shift', 14, 'start'], ['log Z', 200, 'end'], ['cross-entropy', 406, 'end']], s.z.map((r) => [sign(r.c), f2(r.logZ), f6(r.ce)]), 'same loss, different log Z', 1),
  },
  {
    short: 'Embedding decay', chapter: 'concept', title: 'Guard three: no weight decay on the embeddings',
    body: [
      `<p>Weight decay (lesson 1.6) shrinks every weight a little each step: ${raw(FORMULA.decay)}. OLMo says of it: "${say('olmoWd')}"</p>`,
      `<p>Why embeddings? A token's row in the embedding table gets a gradient only when that token is in the batch, but decay acts on it every step. Our arithmetic, for a row that gets no gradient at all: with a learning rate of ${ED.lr} (one of the Smol playbook's learning-rate runs) and a decay of ${ED.wd} (OLMo's), it keeps ${f6(s.dc.keep)} of its size per step and halves after ${fmtInt(s.dc.half)} steps. After ${fmtInt(ED.steps[1])} steps it is at ${f2(s.dc.rows[1].norm)} of its size. A real row is pushed back up whenever its token appears, so this is the worst case, not a prediction.</p>`,
      `<p>Small embeddings matter because the layer norm after them divides by the size of its input, so a smaller input gives bigger gradients in the early layers (the OLMo report's explanation). Their result: "${say('olmoNorm')}" and "${say('olmoSpike')}" Their fix: "${say('olmoOff')}" The Smol playbook lists it as a stability guard too.</p>`,
    ],
    callout: { kind: 'tip', text: `In PyTorch, give the embedding table its own parameter group with weight decay zero: ${CMD.groups}.` },
    changes: [['+', 'embedding table: weight decay zero']], metrics: chips('no decay on embeds', 'two parameter groups', 'embedding norm settles'),
    scene: () => tableCard('A row with no gradient (our toy)', [['after steps', 14, 'start'], ['size', 200, 'end'], ['gradient scale', 406, 'end']], s.dc.rows.map((r) => [fmtInt(r.n), times(r.norm, 3), times(r.grad, 2)]), 'decay shrinks it', 1),
  },
  {
    short: 'Trade-offs', chapter: 'concept', title: 'Not every recipe uses every guard',
    body: [
      `<p>The guards are not free, and teams differ. The Smol playbook for its SmolLM3 run (a small model): of z-loss, "${say('smolZAbl')}" yet "${say('smolNoZ')}" Of QK-norm: "${say('smolQkLong')}" and "${say('smolNoQk')}" with the reason "${say('smolSmall')}"</p>`,
      `<p>OLMo used all three, in the model report we saved: normalised queries and keys, z-loss and no decay on embeddings. Qwen3's code shows the first of them; we did not read its report, so we do not say what else it uses.</p>`,
      `<p>Our reading: the guards are insurance, and the premium (extra code, a possible quality cost, an unoptimised implementation) is worth more the bigger and longer the run. For each guard, run a short ablation (lesson 1.12 on reading curves) and decide with your own numbers. A late rescue exists too: "${say('smolMarin')}" (the Marin team's QK-norm, quoted from the playbook).</p>`,
    ],
    callout: { kind: 'warn', text: 'A guard that hurts long-context quality or slows the step may not be worth it for a small, short run.' },
    changes: [['~', 'guards are choices, not rules']], metrics: chips('per run', 'quality or speed', 'depends on size'),
    scene: () => textCard('Who used what (from the sources)', [
      'OLMo: all three guards',
      'SmolLM3: neither z-loss nor QK-norm',
      'Qwen3 code: QK-norm',
      'decide with your own ablations',
    ], 'insurance has a price'),
  },
  {
    short: 'Anyway', chapter: 'concept', title: 'When a spike comes anyway: clip, or rewind and skip',
    body: [
      `<p>Two tools act on the spike itself. <b>Gradient clipping</b> caps the size of the gradient. The PyTorch documentation describes it: ${code('clipDoc')} ${code('clipNorm')} (PyTorch 2.9; ${raw(CMD.clip)}). The playbook suggests: "${say('smolClip')}" <b>Rewind and skip</b>: "${say('smolSkip')}" PaLM did it by hand: "${say('palmRewind')}"</p>`,
      `<p>In our toy (the bad batches from step ${SP.at}): with the gradient norm clipped at ${SP.clip}, the peak is ${f3(p.clip.peak)} and the end loss ${f6(p.clip.end)} (the same clipping on a clean run ends at ${f6(p.cleanClip.end)}). With rewind and skip, the toy run goes back to the last checkpoint (step ${p.lastCk}; it holds the weights and Adam's two running averages), reads the ${SP.len} bad batches and throws them away. The loss never jumps: peak ${f3(p.skip.peak)}, end ${f6(p.skip.end)}, next to ${f6(p.clean.end)} for a clean run. Before step ${SP.at} the replay matches the original exactly.</p>`,
      `<p>The price of the rewind, our arithmetic: ${EXPR.redo} steps done again, ${pct(p.redoShare, 0)} of the run. Rewinding is cheap when checkpoints are close and when you notice the spike early. Clipping cannot undo damage that is done, and it is not free: at this level it also slows the clean run in our toy (end loss ${f6(p.cleanClip.end)} against ${f6(p.clean.end)}).</p>`,
    ],
    callout: { kind: 'insight', text: 'Clipping limits the damage of one batch; rewinding and skipping avoids it, at the cost of redoing steps.' },
    changes: [['+', 'clip the gradient norm'], ['+', 'rewind and skip the bad batches']], metrics: chips('clip, or rewind', `${fmtInt(p.redo)} steps redone`, 'run back on track'),
    scene: () => tableCard('End loss after bad batches (toy)', T2, [
      ['clean run', f6(p.clean.end)],
      ['nothing done', f6(p.through.end)],
      [`clip at ${SP.clip}`, f6(p.clip.end)],
      ['rewind, skip', f6(p.skip.end)],
    ], 'treated runs recover', 3),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Before, during and after',
    body: [
      `<p>Before: choose the guards (normalised queries and keys, z-loss, no decay on embeddings), test each in a short ablation, set clipping, save checkpoints often. During: log the loss and the gradient norm (lesson 1.12) every step. After a spike: if the loss returns, keep going; if recovery is very slow, rewind to before it and skip the bad batches; if the run diverges or plateaus worse, change something first (learning rate, data, a guard), then resume.</p>`,
      `<p>What we did not show: any run of a real model. The toy shows the shape of each effect, and the papers show the real runs with their own setups. Next: how text becomes tokens, starting with how BPE builds a vocabulary (lesson 2.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Guards first, then watch, then clip or rewind, and change the setup if the loss does not come back.' },
    changes: [['+', 'three guards, two recovery tools']], metrics: chips('all', 'a little per step', 'fewer lost runs'),
    scene: () => textCard('Stability checklist', [
      'guards: qk-norm, z-loss, no embedding decay',
      'log loss and gradient norm every step',
      'clip, or rewind and skip',
      'plateau or divergence: change the setup',
    ], 'before, during, after'),
  },
];

export const lesson = {
  id: 't1-stability-by-design', number: '1.13', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Stability by design',
  summary: 'Which guards built into a language-model recipe (normalised queries and keys, z-loss, no weight decay on the embeddings) make loss spikes rarer, and when to clip, rewind or change the setup, with small seeded demos.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.1 How BPE builds a vocabulary', nextHref: '#/2.1/1',
  metrics: [{ key: 'guard', label: 'Guard' }, { key: 'cost', label: 'Costs' }, { key: 'effect', label: 'Does' }],
  legend: [],
  goals: [
    { text: 'The two kinds of loss spike', step: 2 },
    { text: 'What QK-norm and z-loss stop', step: 4 },
    { text: 'Why embeddings skip weight decay', step: 8 },
    { text: 'When to clip, rewind or change the setup', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-stability-by-design.py', import.meta.url), 'Four small demos: attention scores with and without normalised queries and keys, z-loss on shifted scores, weight decay on an embedding row, and bad batches in lesson 1.8\'s Adam toy with clipping and rewind. Change a scale, the clip level or the bad-batch size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-stability-by-design/math.js'),
  },
};
