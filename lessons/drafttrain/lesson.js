// Lesson 5.28a: training a drafter for your model. Every fact comes from ./math.js; no number is typed here
// (tests/check-drafttrain.mjs fails if one is).
import {
  story, quiz, say, EXPR, LAYERS, SEQ, RUN, EPOCHS, SANITY, EAGLE_DATA, EAGLE_GAIN, FASTMTP, LR, DRAFT_V, CMD, FORMULA, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtTB, fmtMB, fmtMs, times, pct, f2, GF, PF,
} from './math.js';
import { QW, CARD } from '../drafting2/math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const plain = (k) => `<code>${esc(say(k).split('`').join(''))}</code>`;   // a quote shown without its markdown marks
const chips = (stage, size, result, sub = 'what you get') => ({ stage: metric(stage, 'pipeline stage'), size: metric(size, 'what it takes'), result: metric(result, sub) });

const steps = [
  {
    short: 'Why train', chapter: 'problem', title: 'A drafter for a model nobody has trained one for',
    body: [
      `<p>Lesson 5.28 used a drafter someone had already trained for Qwen3-8B. Often there is none: your model is new, you fine-tuned or quantised it, or your traffic (another language, thinking on, long code) differs from what the drafter saw. Then you train your own.</p>`,
      `<p>An EAGLE-3 drafter learns from the big model's own hidden states, so training needs the big model running too. The job has five parts: answers written by your model; its hidden states on those answers; training the small drafter; saving it in a form the engine reads; serving it and measuring acceptance.</p>`,
      `<p>This lesson walks through them with the vLLM project's training library, speculators, which writes drafters that vLLM ${VERSION} loads directly, and puts numbers on each part for Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'Training a drafter means running the big model to produce its answers and its hidden states, then fitting one small layer to them.' },
    changes: [['+', 'five stages']], metrics: chips('—', '—', '—'),
    scene: () => textCard('The pipeline', [
      'your model writes the answers',
      'capture its hidden states',
      'train the drafter on them',
      'save, serve, measure acceptance',
    ], 'answers, states, train, serve'),
  },
  {
    short: 'Own answers', chapter: 'concept', title: 'Train on answers your model wrote',
    body: [
      `<p>The first rule: "${say('onPolicy')}" That is called on-policy data: training text written by the model you will serve. The reason: "${say('regenWhy')}" A dataset's answers were written by other people or other models; your model would have said something else, and the drafter must guess your model.</p>`,
      `<p>The papers are not one-sided. EAGLE's setup: "${say('egSetup')}" (MT-bench). A drafter trained on a fixed dataset gave ${times(EAGLE_DATA.fixed)}, one trained on answers from the target ${times(EAGLE_DATA.own)}: a gain of ${times(EAGLE_GAIN)} (our subtraction). The authors call it small and kept a fixed dataset to save cost: "${say('egMarginal')}"</p>`,
      `<p>So the case for regenerating rests on other evidence. The speculators docs make it a rule (above). EAGLE-3 does it: "${say('e3Regen')}" And FastMTP, for a model's own MTP head (a small extra layer inside the model that guesses the next few words, lesson 5.28), measured ${times(FASTMTP.rows[1].x)} with a fixed dataset and ${times(FASTMTP.rows[2].x)} with its own answers (MiMo-7B-RL, on an A10).</p>`,
      `<p>With speculators the tool for this is ${raw(CMD.regen)}: it sends the dataset's prompts to your model served in vLLM and keeps its answers.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the prompts, replace the answers with your own model\'s. EAGLE\'s own test found only a small gain; the speculators docs and EAGLE-3 regenerate anyway.' },
    changes: [['+', `EAGLE: ${times(EAGLE_DATA.fixed)} → ${times(EAGLE_DATA.own)}, a small gain`], ['+', `FastMTP: ${times(FASTMTP.rows[1].x)} → ${times(FASTMTP.rows[2].x)}`]], metrics: chips('answers', 'your model, serving', 'on-policy data'),
    scene: () => barsCard('Fixed vs own answers (two papers)', [
      { label: 'EAGLE, fixed', v: EAGLE_DATA.fixed, text: times(EAGLE_DATA.fixed), color: COL.own },
      { label: 'EAGLE, own', v: EAGLE_DATA.own, text: times(EAGLE_DATA.own), color: COL.hit },
      { label: 'FastMTP, fixed', v: FASTMTP.rows[1].x, text: times(FASTMTP.rows[1].x), color: COL.own },
      { label: 'FastMTP, own', v: FASTMTP.rows[2].x, text: times(FASTMTP.rows[2].x), color: COL.hit },
    ], 'two papers, two setups'),
  },
  {
    short: 'Same settings', chapter: 'concept', title: 'The settings are part of the drafter',
    body: [
      `<p>The answers must come from the same setup you will serve: "${say('sameConfig')}" Chat template, thinking mode, sampling: if they differ at serving time, the drafter guesses a different text.</p>`,
      `<p>Lesson 5.28's Qwen3-8B drafter was trained with thinking off, so it should be served with thinking off. A drafter for thinking-on traffic needs answers written with thinking on.</p>`,
      `<p>The ${raw(CMD.prep)} step then turns the conversations into token ids and a mask that marks the tokens the model wrote; only those are trained on.</p>`,
    ],
    callout: { kind: 'warn', text: 'Regenerate with the exact chat template, thinking mode and sampling you will serve.' },
    changes: [['+', 'same template, same thinking mode']], metrics: chips('answers', 'serving settings', 'matching data'),
    scene: () => textCard('Must match at serving time', [
      'the model\'s weights',
      'the chat template',
      'thinking on or off',
      'the sampling settings',
    ], 'match what you serve'),
  },
  {
    short: 'Hidden states', chapter: 'concept', title: 'Capturing the hidden states',
    body: [
      `<p>vLLM ${VERSION} can save them: "${say('exWhat')}" You run it with ${code('exMethod')} and the ${raw(CMD.connector)}; each request writes a file holding the hidden states, ${plain('exShape')}. One condition: "${say('exChunked')}" (Chunked prefill is a vLLM setting that reads a long prompt in pieces; here it must be off.)</p>`,
      `<p>Which layers: speculators' default is ${code('layersDefault')}, and "${say('lastLayer')}" The docs call that layer ${raw('num_hidden_layers')}: layer ${QW.layers} for Qwen3-8B. So for its ${QW.layers} layers the captured layers are ${LAYERS.join(', ')}. Our reading, from the launcher's words "${say('lastHow')}": the first three feed the fusing layer (the layer that joins three hidden states into one input, lesson 5.28) and the last one is stored as the target's last hidden state.</p>`,
      `<p>The layer ids become part of the drafter: training and serving must use the same ones. A drafter's config names them under ${raw(CMD.layerKey)}; without that, vLLM falls back to its default (lesson 5.28). If you capture custom layers, "${say('layerMatch')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'The drafter learns from specific layers of the big model; those layer ids travel with it to serving.' },
    changes: [['+', `layers ${LAYERS.join(', ')}`]], metrics: chips('hidden states', `${LAYERS.length} layers`, 'one file per request'),
    scene: () => tableCard('Captured per token (Qwen3-8B)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['layers', LAYERS.join(', ')],
      ['numbers per layer', fmtInt(QW.d)],
      ['bytes per token', fmtInt(s.cap.perToken)],
    ], 'four layers, every token'),
  },
  {
    short: 'Disk', chapter: 'concept', title: 'How much it takes: disk and compute',
    body: [
      `<p>Size: ${raw(FORMULA.bytes)}. For Qwen3-8B, ${EXPR.size} = ${fmtInt(s.cap.perToken)} bytes per token; the two bytes assume BF16 (a common compact number format). The speculators tutorial gives the same rule, worked for Llama-3.1-8B (same hidden size): ${code('sizeRule')}. The tutorial calls its first term the average length but uses ${fmtInt(SEQ)}, its sequence-length setting; our reading: that is the maximum. For Qwen3-8B that is ${fmtMB(s.cap.perSample)} for one full-length sample and ${fmtGB(s.cap.perMillion)} per million tokens. A run of ${fmtInt(RUN.samples)} samples of about ${fmtInt(RUN.avgTokens)} tokens (our assumption, not the docs') needs ${fmtGB(s.cap.likely)}; if all were ${fmtInt(SEQ)} tokens, ${fmtTB(s.cap.upper)} (our arithmetic).</p>`,
      `<p>speculators offers two modes: offline, writing everything to disk first and capturing once, and online, where vLLM runs next to the trainer and feeds it live (the tutorial lists disk space for offline mode only), at the cost of GPUs for both at once. The Qwen3-8B example trains ${EPOCHS} epochs (an epoch is one pass over all the samples; ${code('scriptEpochs')}). Our reading: offline trains each epoch from the saved states, online captures again in every epoch.</p>`,
      `<p>Compute, our arithmetic, counting only FLOPs (floating-point operations, single steps of arithmetic) and ignoring attention. A forward pass costs about two FLOPs per parameter per token (${raw(FORMULA.fwd)}, N = the parameter count); a forward plus backward pass about six (${raw(FORMULA.train)}). Per token and per pass: the big model's forward is ${EXPR.target} = ${GF(s.comp.target)}, a slight overestimate because ${raw(FORMULA.fwd)} counts the embedding table, which is only looked up; training the drafter is about ${EXPR.drafter} = ${GF(s.comp.drafter)}. So one capture pass costs ${s.comp.ratio.toFixed(1)}× one training pass per token.</p>`,
      `<p>The whole run (${fmtInt(s.comp.run.tokens)} tokens, ${EPOCHS} epochs): training ${PF(s.comp.run.train)}; capture ${PF(s.comp.run.capOffline)} if done once (offline) or ${PF(s.comp.run.capOnline)} if repeated every epoch (online).</p>`,
    ],
    callout: { kind: 'tip', text: 'Budget disk from tokens × layers × hidden size × two bytes. Capture is paid once offline and once per epoch online.' },
    changes: [['+', `${fmtGB(s.cap.perMillion)} per million tokens`]], metrics: chips('hidden states', fmtGB(s.cap.perMillion), 'per million tokens'),
    scene: () => barsCard('Whole run: capture vs training (our arithmetic)', [
      { label: 'offline', v: s.comp.run.capOffline, text: PF(s.comp.run.capOffline), color: COL.own },
      { label: 'online', v: s.comp.run.capOnline, text: PF(s.comp.run.capOnline), color: COL.own },
      { label: 'training', v: s.comp.run.train, text: PF(s.comp.run.train), color: COL.hit },
    ], 'online repeats the capture'),
  },
  {
    short: 'What trains', chapter: 'concept', title: 'What is trained, and how',
    body: [
      `<p>Only the drafter's own parts are trained. This is the shape of the RedHat Qwen3-8B drafter (lesson 5.28): the fusing layer (${EXPR.fuse}: three hidden states in, one out), one decoder layer, and an output head over ${fmtInt(DRAFT_V)} tokens. Together that is ${fmtInt(s.comp.trained)} parameters; the embedding table is copied from the big model and frozen, and the two add up to the drafter's ${fmtInt(s.comp.total)}. The head's ${fmtInt(DRAFT_V)} tokens are the most frequent in your data, ${pct(s.vocabShare)} of Qwen3's vocabulary. A vocabulary mapping links them to the full vocabulary: "${say('vocabMap')}"</p>`,
      `<p>Training runs the drafter several steps on its own guesses (training-time test, lesson 5.28), so it learns to continue from its own drafts. The loss is the score training tries to lower; it compares the drafter's probabilities q with the big model's p. The speculators default is forward KL (the docs' table row: ${code('lossDefault')}). The docs define the acceptance rate as the overlap of the two: "${say('lossAlpha')}"</p>`,
      `<p>Our reading: forward KL shrinks the gap between p and q, and a smaller gap raises that overlap, the acceptance rate behind the speed-up in lessons 5.25 and 5.26. It does not optimise acceptance directly. The docs offer that too: "${say('lossDirect')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'The default loss shrinks the gap between the drafter\'s and the big model\'s probabilities; our reading: a smaller gap means a higher acceptance rate.' },
    changes: [['+', `${fmtInt(s.comp.trained)} trained parameters`]], metrics: chips('training', `${fmtInt(DRAFT_V)} draft vocabulary`, 'drafter checkpoint'),
    scene: () => textCard('Trained and frozen', [
      'trained: fusing layer, one layer, head',
      'frozen: embedding (copied)',
      `head: top ${fmtInt(DRAFT_V)} tokens of your data`,
      'loss: forward KL, p against q',
    ], 'one layer and a head'),
  },
  {
    short: 'No recipe', chapter: 'concept', title: 'There is no single recipe',
    body: [
      `<p>Sources disagree on settings. Learning rates: ${LR.map((x) => `${x.who} ${x.lr}`).join('; ')}. Epochs: ${EPOCHS} in the speculators Qwen3-8B script, ${FASTMTP.epochs} in FastMTP. The AngelSlim entry is the checkpoint ${raw(CMD.angel)}, a third-party MTP head for Qwen3-8B trained with Tencent's AngelSpec (lesson 5.28).</p>`,
      `<p>So start from the example script for your model and change one thing at a time, measuring acceptance, not only the loss.</p>`,
    ],
    callout: { kind: 'tip', text: 'Copy a working script for a similar model, then change one setting at a time.' },
    changes: [['~', 'settings vary by source']], metrics: chips('training', 'settings', 'vary widely'),
    scene: () => tableCard('Learning rates in the sources', [['source', 14, 'start'], ['rate', 406, 'end']], LR.map((x) => [x.who, x.lr]), 'no single recipe'),
  },
  {
    short: 'First run', chapter: 'concept', title: 'A first run on Qwen3-8B',
    body: [
      `<p>speculators ships an example for Qwen3-8B: ${fmtInt(RUN.samples)} regenerated samples (the script's dataset line reads ${code('scriptData')}), ${EPOCHS} epochs. Its results, on MT-Bench: "${say('scriptBench')}" "${say('san1').replace('# ', '')}", "${say('san2').replace('# ', '')}", and acceptance at the three draft positions ${SANITY.pos.map((x) => `${x}%`).join(', ')}. The script gives no temperature and no thinking mode.</p>`,
      `<p>These per-position numbers fit as cumulative chances: the second position counts only if the first guess was also accepted, and so on. That is why the length is one plus their sum (${s.san.sum.toFixed(2)}), while the rate is their mean (${s.san.mean.toFixed(2)}%) (our check).</p>`,
      `<p>Our floor model (lesson 5.28) gives ${fmtMs(s.san.perWord)} per word, ${times(s.san.speedup)}: above the break-even of ${f2(s.san.breakEven)} words. This assumes the first-run drafter has the same shape as the RedHat one: one layer, a ${fmtInt(DRAFT_V)}-token head, ${CARD.k} guesses. That drafter was never timed; the number is our estimate. The finished RedHat drafter gets ${times(s.san.card[0].speedup)} on coding, a different test set and different training, so we do not read the gap as an effect of data size.</p>`,
      `<p>The script's note, in two pieces: "${say('scriptNote1')}" and "${say('scriptNote2')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A few thousand samples prove the pipeline works; the script itself says the performance will not be very good.' },
    changes: [['+', `first run: ${f2(SANITY.L)} words per round`]], metrics: chips('first run', `${fmtInt(RUN.samples)} samples`, times(s.san.speedup), 'our floor model'),
    scene: () => barsCard('Words per round, three guesses', [
      { label: 'MT-Bench run', v: SANITY.L, text: f2(SANITY.L), color: COL.own },
      { label: 'RedHat, coding', v: CARD.coding[CARD.k - 1], text: f2(CARD.coding[CARD.k - 1]), color: COL.hit },
    ], 'different test sets'),
  },
  {
    short: 'Serve it', chapter: 'concept', title: 'Loading it in vLLM',
    body: [
      `<p>A speculators checkpoint names its target model, so when that target is a model repository on Hugging Face one command serves it: ${code('serveOne')}. To change the number of guesses, use the long form of lesson 5.28 with ${raw(CMD.specConfig)}.</p>`,
      `<p>For a local fine-tune that one command fails: "${say('verifierRemote')}" Instead give the target's path to vllm serve and the drafter through the config: ${code('localServe')} with the drafter's path, the method ${raw(CMD.eagle)} and the number of guesses inside it.</p>`,
      `<p>vLLM ${VERSION} maps the drafter's architecture to its own classes; for EAGLE-3 it knows two: ${code('archQwen')} and ${code('archLlama')}.</p>`,
      `<p>Then measure, as in lesson 5.26. Our reading: the mean acceptance length from vLLM's metrics should be near the training run's number (a different test set, so only roughly). If it is much lower, check first that the ${raw(CMD.layerKey)} in the checkpoint's config equals the layer ids you captured, then the vocabulary mapping, the target weights, the chat template and the thinking mode. We found no warning for a mismatch in the docs we saved.</p>`,
    ],
    callout: { kind: 'tip', text: 'Serve the best checkpoint and compare vLLM\'s mean acceptance length with the training run\'s.' },
    changes: [['+', 'vllm serve checkpoint_best']], metrics: chips('serving', 'one command', 'measured acceptance'),
    scene: () => textCard('If acceptance drops at serving', [
      'same layer ids?',
      'same vocabulary mapping?',
      'same target weights?',
      'same template and thinking mode?',
    ], 'check what must match'),
  },
  {
    short: 'MTP', chapter: 'concept', title: 'Training an MTP head',
    body: [
      `<p>For a model that ships an MTP head, the job is to fine-tune it so it continues from its own drafts. FastMTP did that for one model (MiMo-7B-RL, on an A10 with SGLang, one request): "${say('fmData')}" Decoding speed against no speculation: ${FASTMTP.rows.map((r) => `${r.label} ${times(r.x)}`).join(', ')}.</p>`,
      `<p>Qwen3-8B ships no MTP weights (our reading), so a head is trained from scratch: ${raw(CMD.angel)}, trained with AngelSpec (introduced above), is one. Serving it needs code that is not in vLLM ${VERSION}. For Qwen3-8B on this engine, EAGLE-3 is the trainable path.</p>`,
    ],
    callout: { kind: 'insight', text: `On MiMo-7B-RL an MTP head went from ${times(FASTMTP.rows[0].x)} to ${times(FASTMTP.rows[2].x)} with training on its own answers; a smaller draft vocabulary took it to ${times(FASTMTP.rows[3].x)}.` },
    changes: [['+', `FastMTP, MiMo-7B-RL, A10: ${times(FASTMTP.rows[0].x)} → ${times(FASTMTP.rows[2].x)} with own answers (${times(FASTMTP.rows[3].x)} with a smaller vocabulary)`]], metrics: chips('MTP', `${FASTMTP.samples} samples`, times(FASTMTP.rows[2].x), 'own answers, MiMo-7B-RL'),
    scene: () => barsCard('FastMTP on MiMo-7B-RL (paper)', FASTMTP.rows.map((r, i) => ({ label: ['shipped head', 'fixed data', 'own answers', '+ small vocab'][i], v: r.x, text: times(r.x), color: i < 2 ? COL.own : COL.hit })), 'train it on its own answers'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The checklist',
    body: [
      `<p>Answers: written by your model, with the template, thinking mode and sampling you serve. Hidden states: the layers you will serve with, budgeted at ${fmtGB(s.cap.perMillion)} per million tokens for Qwen3-8B. Training: one layer and a small head, a loss that shrinks the gap between p and q (default: forward KL), a few thousand samples to test the pipeline and far more for a product.</p>`,
      `<p>Serving: one command for a speculators checkpoint with a remote target, the long form for a local one, then the mean acceptance length against the training run's. Other tools do the same job with different exits. SpecForge (the SGLang team's drafter trainer: "${say('specforgeWhat')}") targets SGLang. NVIDIA's ModelOpt (its model-optimisation library, with a speculative decoding example) exports a checkpoint that vLLM can use: "${say('modeloptOpt')}"</p>`,
      `<p>Next: structured output, where the engine forces the model to follow a grammar (lesson 5.29).</p>`,
    ],
    callout: { kind: 'tip', text: 'Same model, same settings, same layers, same vocabulary, from capture to serving.' },
    changes: [['+', 'from data to serving']], metrics: chips('all', 'five stages', 'your drafter'),
    scene: () => textCard('Train your own drafter', [
      'regenerate answers with your model',
      'capture the chosen layers',
      'train one layer and a small head',
      'serve and compare acceptance',
    ], 'end to end'),
  },
];

export const lesson = {
  id: 'drafttrain', number: '5.28a', track: 'Track 5: Inference engineering', section: 'E. Shortcuts and controls',
  title: 'Training a drafter for your model',
  summary: `How to train an EAGLE-3 drafter for your own model: answers from the model itself, its hidden states, what is trained, what it costs for Qwen3-8B, and serving it in vLLM ${VERSION}.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.29 Structured output', nextHref: '#/5.29/1',
  metrics: [{ key: 'stage', label: 'Stage' }, { key: 'size', label: 'Takes' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the answers must be your model\'s', step: 2 },
    { text: 'Capturing hidden states, and the cost', step: 4 },
    { text: 'What is trained, and a first run', step: 6 },
    { text: 'Serving it, and MTP heads', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./drafttrain.py', import.meta.url), 'The sizes of a training run for Qwen3-8B: hidden-state bytes per token and per run, compute per training token, and a check of the first run\'s numbers. Change the layers, samples or lengths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/drafttrain/math.js'),
  },
};
