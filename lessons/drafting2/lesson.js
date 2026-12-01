// Lesson 5.28: EAGLE and multi-token heads. Every fact comes from ./math.js; no number is typed here
// (tests/check-drafting2.mjs fails if one is).
import {
  story, quiz, say, MTP_WARN, tryState, SMALL, SMALL_READ, QW, DRAFT_V, CARD_PARAMS, CARD, EAGLE1_SMALL_LM, EAGLE1_FIG4, EAGLE1_TOKENS, EAGLE3, EAGLE3_BATCH, DSV3, TRY, FORMULA,
  CONFIG_E3, CONFIG_MTP, VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtGB, times, pct, f2,
} from './math.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (step, round, be) => ({ step: metric(step, 'draft step (floor)'), round: metric(round, 'round (floor)'), be: metric(be, 'break-even: words a round must give') });
const chipSmall = chips(fmtMs(s.smallStep, 3), fmtMs(s.small.total), (s.small.total / s.plain).toFixed(2));
const chipE3 = chips(fmtMs(s.step.s, 3), fmtMs(s.e3.total), s.e3.breakEven.toFixed(2));
const chipMtp = chips(fmtMs(s.mtp.s, 3), fmtMs(s.m3.total), s.m3.breakEven.toFixed(2));
const none = chips('—', '—', '—');
const lastI = EAGLE3_BATCH.bs.length - 1;

const steps = [
  {
    short: 'Why not a small model', chapter: 'problem', title: 'A small model drafts from scratch',
    body: [
      `<p>Lesson 5.25's drafter, Qwen3-0.6B, is a whole model. To guess the next word it reads ${fmtGB(SMALL_READ)} of its own weights and its own KV cache, and it understands the text only from the tokens: everything the big model already worked out about the chat is thrown away. Each of its steps costs at least ${fmtMs(s.smallStep, 3)} on our floor, and a round of five guesses ${fmtMs(s.small.total)}: it must give more than ${(s.small.total / s.plain).toFixed(2)} words to beat plain decoding (the break-even of lesson 5.26).</p>`,
      `<p>The EAGLE authors measured how much that matters. They used a 7B model as the drafter for the bigger Vicuna and LLaMA2-Chat models; "${say('e1Iter')}" The result: "${say('e1SmallLM')}" Training that drafter to agree more with the big model (distillation) helped only a little, and they say why: "${say('e1Bottleneck')}"</p>`,
      `<p>This lesson follows two answers: a drafter that starts from the big model's own hidden states (EAGLE, up to EAGLE-3), and a drafter trained inside the big model itself (multi-token prediction, MTP).</p>`,
    ],
    callout: { kind: 'warn', text: 'A separate small model pays to rebuild, from tokens alone, an understanding the big model already has.' },
    changes: [['+', `small model: ${fmtMs(s.smallStep, 3)} a step`]], metrics: chipSmall,
    scene: () => tableCard('A 7B drafter, best K (EAGLE paper)', [['target', 14, 'start'], ['speed-up', 406, 'end']], [
      ['13B', 'none'], ['Vicuna-33B', times(EAGLE1_SMALL_LM.b33)], ['70B', times(EAGLE1_SMALL_LM.b70)],
    ], 'the drafter\'s cost eats the gain'),
  },
  {
    short: 'Features', chapter: 'concept', title: 'EAGLE: draft from the big model\'s features',
    body: [
      `<p>EAGLE's first idea: "${say('e1Simpler')}" A feature here is the big model's hidden state just before its output layer: "${say('e1Feature')}" After every check the big model has those features anyway.</p>`,
      `<p>So the drafter can be tiny: one decoder layer that takes the last features and predicts the next one, then turns it into a word with the big model's own output layer. "${say('e1Reuse')}"</p>`,
      `<p>In the paper's Figure 4 test (Vicuna 7B, MT-bench, greedy decoding), a drafter that predicts features did better than one that predicts tokens: "${say('e1Fig4a')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'An EAGLE drafter starts from what the big model already computed, so one layer of its own is enough.' },
    changes: [['+', `features: ${times(EAGLE1_FIG4.token)} → ${times(EAGLE1_FIG4.feature)}`]], metrics: none,
    scene: () => textCard('An EAGLE drafter', [
      'input: the big model\'s last features',
      'one decoder layer of its own',
      'embedding and output layer: shared',
      'output: a guess for the next word',
    ], 'one layer, shared ends'),
  },
  {
    short: 'One step ahead', chapter: 'concept', title: 'Give the drafter the sampled word',
    body: [
      `<p>Features have one weakness. The big model samples a word, and the next feature depends on which word came out: "${say('e1Ambig')}" From the feature alone, the drafter cannot know which word was picked.</p>`,
      `<p>EAGLE's fix: "${say('e1Ahead')}" The drafter sees the feature and the word that was actually chosen. In the same test, "${say('e1Fig4b')}"</p>`,
      `<p>This is what separates EAGLE from Medusa's heads (lesson 5.27): a head guesses several places ahead from one hidden state, blind to the words picked in between; an EAGLE drafter runs again for each guess, with each new word as input.</p>`,
    ],
    callout: { kind: 'tip', text: 'Feed the drafter the feature and the word that was really sampled; that removes the guesswork about which path the text took.' },
    changes: [['+', `${times(EAGLE1_FIG4.feature)} → ${times(EAGLE1_FIG4.shifted)}`]], metrics: none,
    scene: () => barsCard('Drafter inputs (EAGLE Fig. 4, Vicuna 7B)', [
      { label: 'tokens', v: EAGLE1_FIG4.token, text: times(EAGLE1_FIG4.token), color: COL.own },
      { label: 'features', v: EAGLE1_FIG4.feature, text: times(EAGLE1_FIG4.feature), color: COL.mixed },
      { label: '+ next word', v: EAGLE1_FIG4.shifted, text: times(EAGLE1_FIG4.shifted), color: COL.hit },
    ], 'features plus the sampled word'),
  },
  {
    short: 'Still exact', chapter: 'concept', title: 'Trees, and still the big model\'s output',
    body: [
      `<p>EAGLE checks its guesses with the rule of lesson 5.25, so the output keeps the big model's distribution: the paper applies speculative sampling at every node, "${say('e1Exact')}". With that, "${say('e1Tokens')}" (in its tests, one request at a time).</p>`,
      `<p>Those numbers come from trees of guesses, like Medusa's. EAGLE-2 made the tree change with the text: "${say('e2Context')}" It found that "${say('e2Calib')}", so it can grow the tree where the drafter is confident, without asking the big model.</p>`,
      `<p>vLLM ${VERSION} checks one chain of guesses, not a tree (our reading of its config, lesson 5.27), so tree results are not what it runs.</p>`,
    ],
    callout: { kind: 'warn', text: 'EAGLE and EAGLE-2 headline numbers use trees; vLLM\'s EAGLE checks a chain.' },
    changes: [['~', 'trees in papers, chains in vLLM']], metrics: none,
    scene: () => tableCard('EAGLE family', [['version', 14, 'start'], ['guesses checked as', 406, 'end']], [
      ['EAGLE (paper)', 'a fixed tree'],
      ['EAGLE-2 (paper)', 'a tree shaped by confidence'],
      [`vLLM ${VERSION}`, 'one chain of K'],
    ], 'chains in vLLM'),
  },
  {
    short: 'EAGLE-3', chapter: 'concept', title: 'EAGLE-3: predict words, read three layers',
    body: [
      `<p>EAGLE-3 found that predicting features held the drafter back: more training data hardly helped. So it is "${say('e3Abandon')}"</p>`,
      `<p>The fused input takes l, m and h, the features of a low, a middle and a high layer: "${say('e3Fuse')}" (the paper's k is the hidden size, ${fmtInt(QW.d)} for Qwen3-8B, not the K of guesses). Training-time test: "${say('e3Simulate')}" At the second guess the drafter has no big-model feature for its own first guess, so it learns to work from its own outputs.</p>`,
      `<p>The paper's result: "${say('e3Speed')}" (one request at a time; trees again).</p>`,
    ],
    callout: { kind: 'insight', text: 'EAGLE-3 predicts words directly from a low, a middle and a high layer of the big model, and trains on its own drafts.' },
    changes: [['+', `${EAGLE3.lo.toFixed(1)}× to ${EAGLE3.hi.toFixed(1)}× (paper)`]], metrics: none,
    scene: () => textCard('An EAGLE-3 drafter', [
      'low + middle + high layers of the target',
      'joined, then one FC layer down',
      'one decoder layer, own small head',
      'trained on its own earlier guesses',
    ], 'three layers in, words out'),
  },
  {
    short: 'In vLLM', chapter: 'concept', title: 'EAGLE-3 for Qwen3-8B in vLLM',
    body: [
      `<p>An EAGLE-3 drafter for our model exists: RedHatAI/Qwen3-8B-speculator.eagle3. Its card gives ${raw(CONFIG_E3)}. It notes: "${say('rhNoThink')}" and "${say('rhTemplate')}" So our chat runs with thinking off (our choice, to match the drafter).</p>`,
      `<p>The target must hand over its hidden states; otherwise vLLM stops with ${code('e3uErr')}. Qwen3 can (${code('q3Supports')}). If the drafter's config names no layers, vLLM uses ${code('itfLayers')}: for Qwen3-8B's ${QW.layers} layers, layers ${s.defaultLayers.join(', ')} (our reading of the code).</p>`,
      `<p>As with the small drafter, vLLM's default draws the drafter's top word (${code('cfgDraftGreedy')}), and the check of lesson 5.25 keeps the output exact.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the drafter with the chat template and thinking mode it was trained on.' },
    changes: [['+', `method "eagle3", K = ${CARD.k}`]], metrics: chipE3,
    scene: () => tableCard('RedHat EAGLE-3 drafter', [['setting', 14, 'start'], ['value', 406, 'end']], [
      ['K (card)', String(CARD.k)],
      ['thinking', 'off'],
      ['layers (vLLM default)', s.defaultLayers.join(', ')],
      ['draft vocabulary', fmtInt(DRAFT_V)],
    ], 'card settings'),
  },
  {
    short: 'Its bytes', chapter: 'concept', title: 'Where the drafter\'s bytes are',
    body: [
      `<p>The drafter has ${fmtInt(CARD_PARAMS)} parameters. Rebuilt from Qwen3-8B's shape: a copy of the embedding table ${fmtInt(s.d.emb)}; the fusing layer (three hidden states in, one out) ${fmtInt(s.d.fc)}; one decoder layer with a double-width input ${fmtInt(s.d.layer)}; its output head ${fmtInt(s.d.head)}; a final norm ${fmtInt(s.d.finalNorm)}. The sum is exactly the card's count (our arithmetic).</p>`,
      `<p>Its head covers only ${fmtInt(DRAFT_V)} words, not Qwen3's ${fmtInt(QW.V)} (${code('rhDraftV')}): words outside that list can never be guessed (our reading of the config). A draft step reads the layer and that head, ${fmtGB(s.step.bytes)}: ${fmtMs(s.step.s, 3)} on our floor, plus ${fmtMs(s.fc, 3)} once per round for the fusing layer.</p>`,
      `<p>With a full-vocabulary head the same drafter would take ${fmtMs(s.full.s, 3)} a step, and the head would be ${pct(s.headShareFull)} of what it reads; trimmed, the head is ${pct(s.headShareTrim)} and the step ${pct(s.vocabSave)} cheaper. Medusa's heads in lesson 5.27 showed the same thing.</p>`,
    ],
    callout: { kind: 'insight', text: 'With a full vocabulary the output head is most of a draft step; trimming it is what makes an EAGLE-3 step cheap.' },
    changes: [['-', `${fmtMs(s.smallStep, 3)} → ${fmtMs(s.step.s, 3)} a step`]], metrics: chipE3,
    scene: () => barsCard('One draft step (floor)', [
      { label: 'Qwen3-0.6B', v: s.smallStep, text: fmtMs(s.smallStep, 3), color: COL.own },
      { label: 'EAGLE-3, full head', v: s.full.s, text: fmtMs(s.full.s, 3), color: COL.mixed },
      { label: 'EAGLE-3, small head', v: s.step.s, text: fmtMs(s.step.s, 3), color: COL.hit },
    ], 'the head is the cost'),
  },
  {
    short: 'Card numbers', chapter: 'concept', title: 'What the card measured',
    body: [
      `<p>The card lists acceptance lengths for one to seven guesses. For coding: ${CARD.coding.map(f2).join(', ')}; math: ${CARD.math.map(f2).join(', ')}; summaries: ${CARD.summary.map(f2).join(', ')}. With one guess the values are above one, so we read them as words per round including the bonus word (the card does not define the term).</p>`,
      `<p>Each extra guess adds the chance that all guesses so far pass. For coding the additions are ${s.inc.map(f2).join(', ')}: they fall to the third guess, stay about level at the fourth, and are near zero from the fifth (a chance cannot grow, so the rise at the end is noise, our reading).</p>`,
      `<p>Conditions matter. The card's benchmark section lists ${say('rhHw').replace('- hardware: ', '')}, ${say('rhVllm').replace('- ', '')} and ${say('rhTemp').replace('- ', '')}; it does not state the conditions of the acceptance table itself. Not an H100, not ${VERSION}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Each extra guess adds the chance that every guess so far passes; when that is small, stop adding guesses.' },
    changes: [['+', `coding, K = ${CARD.k}: ${f2(CARD.coding[CARD.k - 1])} words`]], metrics: chipE3,
    scene: () => barsCard('Coding: what each guess adds', s.inc.slice(0, 5).map((x, i) => ({ label: `guess ${i + 1}`, v: Math.max(x, 0.001), text: f2(x), color: i < CARD.k ? COL.hit : COL.own })), `K = ${CARD.k} on the card`),
  },
  {
    short: 'Speed-up', chapter: 'concept', title: 'The speed-up on our floor',
    body: [
      `<p>A round with ${CARD.k} guesses costs ${CARD.k} draft steps, the fusing layer and one check: ${fmtMs(s.e3.total)} on our floor, so it pays above ${s.e3.breakEven.toFixed(2)} words. With the card's lengths: ${s.tasks.map((t) => `${t.t} ${f2(t.L)} words, ${fmtMs(t.perWord)} per word, ${times(t.speedup)}`).join('; ')}.</p>`,
      `<p>The nearest measurement on an H100 is in the EAGLE-3 paper, on Llama-3.1-8B in SGLang, one request: "${say('e3H100')}" That is ${times(s.sg)} for EAGLE-3. "${say('e3Who')}"</p>`,
      `<p>Our numbers are floors, which leave out every overhead, so they are optimistic, and they mix the card's A100 acceptance lengths with an H100 floor. On our floor K = ${s.bestK[0].k} is slightly faster than the card's ${CARD.k}. The paper's number is a different model, engine and hardware, and it does not state the draft shape for that table. Measure on your own setup before trusting either.</p>`,
    ],
    callout: { kind: 'insight', text: `Our model predicts about ${times(s.tasks[0].speedup)} on coding for one chat (not measured here); the paper measured ${times(s.sg)} for a similar-sized model on an H100.` },
    changes: [['+', `coding ${times(s.tasks[0].speedup)} (floor)`]], metrics: chipE3,
    scene: () => tableCard(`EAGLE-3, K = ${CARD.k} (floor)`, [['task', 14, 'start'], ['words', 230, 'end'], ['per word', 320, 'end'], ['speed-up', 406, 'end']],
      s.tasks.map((t) => [t.t, f2(t.L), fmtMs(t.perWord), times(t.speedup)]), 'about two times for one chat'),
  },
  {
    short: 'Batch', chapter: 'concept', title: 'With many requests',
    body: [
      `<p>The SGLang team also measured larger batches on an H100 (Llama-3.1-8B, SGLang v0.4.4, throughput against no speculation): "${say('e3Setup')}" EAGLE-3: ${EAGLE3_BATCH.bs.map((b, i) => `${b} requests ${times(EAGLE3_BATCH.eagle3[i])}`).join(', ')}. EAGLE: ${EAGLE3_BATCH.bs.map((b, i) => `${times(EAGLE3_BATCH.eagle[i])}`).join(', ')}.</p>`,
      `<p>So EAGLE-3 keeps a gain at a batch of ${EAGLE3_BATCH.bs[lastI]} ("${say('e3Batch64')}"), while EAGLE falls below one from ${s.eagleBelowOne} requests. The table cannot say whether that is because EAGLE-3 is cheaper per step or accepted more often; our reading, from lesson 5.26: both help it pay at larger batches.</p>`,
    ],
    callout: { kind: 'tip', text: `In the SGLang test EAGLE-3 still paid at a batch of ${EAGLE3_BATCH.bs[lastI]} while EAGLE did not.` },
    changes: [['-', `${times(EAGLE3_BATCH.eagle3[0])} → ${times(EAGLE3_BATCH.eagle3[lastI])} by batch ${EAGLE3_BATCH.bs[lastI]}`]], metrics: chipE3,
    scene: () => barsCard('EAGLE-3 throughput gain (SGLang, H100)', s.batchShown.map((i) => ({ label: `${EAGLE3_BATCH.bs[i]} requests`, v: EAGLE3_BATCH.eagle3[i], text: times(EAGLE3_BATCH.eagle3[i]), color: COL.hit })), `still above one at a batch of ${EAGLE3_BATCH.bs[lastI]}`),
  },
  {
    short: 'MTP', chapter: 'concept', title: 'Multi-token prediction: a drafter trained into the model',
    body: [
      `<p>DeepSeek-V3 trains extra modules with the model from the start: "${say('dsModules')}" Each module (DeepSeek's depth k) is one transformer block that combines the model's hidden state with the embedding of the next word (${raw(FORMULA.mtp)}), and "${say('dsEmb')}" "${say('dsHead')}" They use one: "${say('dsDepth')}"</p>`,
      `<p>The modules mainly help training, so "${say('dsDiscard')}" But "${say('dsRepurpose')}" Used that way, "${say('dsAccept')}", "${say('dsTps')}" (DeepSeek's own number; the report gives no batch size or hardware for it).</p>`,
      `<p>The difference from EAGLE: an MTP module is trained with the model, during pretraining; an EAGLE drafter is trained afterwards for a frozen model.</p>`,
    ],
    callout: { kind: 'insight', text: 'An MTP module is a one-block drafter that the model learned during pretraining, sharing its embedding and output head.' },
    changes: [['+', `second-word acceptance ${pct(DSV3.lo)}–${pct(DSV3.hi)}`]], metrics: none,
    scene: () => textCard('An MTP module (DeepSeek-V3)', [
      'hidden state + next word\'s embedding',
      'one transformer block',
      'shared embedding and output head',
      'trained with the model',
    ], 'trained in, not bolted on'),
  },
  {
    short: 'MTP in vLLM', chapter: 'concept', title: 'MTP in vLLM, and on Qwen3-8B',
    body: [
      `<p>vLLM ${VERSION}: "${say('mtpWhat')}" "${say('mtpNoModel')}" The config is ${raw(CONFIG_MTP)}; "${say('mtpOne')}" With one MTP module, more tokens reuse that layer and vLLM warns: "${MTP_WARN}". A checkpoint with several modules can use them in turn (${code('mtpMulti')} decides).</p>`,
      `<p>Qwen3-8B's config has no MTP layer. A third-party checkpoint, AngelSlim/Qwen3-8B-MTP-TTT3, adds one: one block, a projection and three norms, ${fmtInt(s.mod.total)} parameters (our count matches its extra size). A draft step would read that block plus the shared full output head: ${fmtMs(s.mtp.s, 3)} on our floor; a round of one guess, the default, ${fmtMs(s.m1.total)}, and of ${CARD.k} (the layer reused) ${fmtMs(s.m3.total)}. Its card says: "${say('amtpPr')}" That pull request is not part of ${VERSION}, so we cannot say it loads.</p>`,
      `<p>The shared head is most of that step. "${say('mtpHeadWhen')} ${say('mtpHeadQ')} (Model Runner V2)." "${say('mtpHeadSame')}" At one byte per weight an FP8 copy halves the head's bytes (our arithmetic); its effect on speed is not measured here.</p>`,
    ],
    callout: { kind: 'warn', text: 'MTP shares the full output head, so its steps read more than a trimmed EAGLE-3 drafter; a quantised copy halves the head\'s bytes.' },
    changes: [['~', `MTP step: ${fmtMs(s.mtp.s, 3)} (what-if)`]], metrics: chipMtp,
    scene: () => barsCard('One draft step (floor)', [
      { label: 'EAGLE-3', v: s.step.s, text: fmtMs(s.step.s, 3), color: COL.hit },
      { label: 'MTP (what-if)', v: s.mtp.s, text: fmtMs(s.mtp.s, 3), color: COL.mixed },
      { label: 'Qwen3-0.6B', v: s.smallStep, text: fmtMs(s.smallStep, 3), color: COL.own },
    ], 'shared head, full price'),
  },
  {
    short: 'Compare', chapter: 'result', title: 'Four drafters for one model',
    body: [
      `<p>On our floor, for one chat on Qwen3-8B: the small model, ${fmtMs(s.smallStep, 3)} a step, ${fmtMs(s.small.total)} a round of five, break-even ${(s.small.total / s.plain).toFixed(2)} words; EAGLE-3, ${fmtMs(s.step.s, 3)}, ${fmtMs(s.e3.total)} a round of ${CARD.k}, ${s.e3.breakEven.toFixed(2)}; an MTP module (what-if) at its default of one guess, ${fmtMs(s.mtp.s, 3)}, ${fmtMs(s.m1.total)}, ${s.m1.breakEven.toFixed(2)}; lookup (lesson 5.27), about zero and ${(s.plain / s.plain).toFixed(2)}.</p>`,
      `<p>EAGLE-3 with its trimmed head costs less per step than the small model; an MTP module that reads the full shared head costs slightly more. That drafters reading the big model's state also guess better is the papers' result (EAGLE's tests above), not measured here for Qwen3-8B. All keep the output exact, because all go through the same check.</p>`,
      `<p>Next: how such a drafter is trained for your own model (lesson 5.28a).</p>`,
    ],
    callout: { kind: 'insight', text: 'A drafter that reads the big model\'s state needs only one layer; its output head then decides most of its cost.' },
    changes: [['+', 'four drafters compared']], metrics: chipE3,
    scene: () => tableCard('Per round, on our floor', [['drafter', 14, 'start'], ['step', 230, 'end'], ['round', 320, 'end'], ['break-even', 406, 'end']], [
      ['Qwen3-0.6B', fmtMs(s.smallStep, 3), fmtMs(s.small.total), (s.small.total / s.plain).toFixed(2)],
      ['EAGLE-3', fmtMs(s.step.s, 3), fmtMs(s.e3.total), s.e3.breakEven.toFixed(2)],
      ['MTP, one guess', fmtMs(s.mtp.s, 3), fmtMs(s.m1.total), s.m1.breakEven.toFixed(2)],
    ], 'own state, small head'),
  },
];

// ---------- Try it ---------------------------------------------------------------

function tryIt(el) {
  el.innerHTML = `<h2>Try it: drafter, guesses, task</h2>
    <p class="lead">Qwen3-8B alone on one H100, by our floor. The words per round come from the RedHat EAGLE-3 card for that task and number of guesses; for the other drafters they show what the same acceptance would be worth.</p>
    <div class="try-grid">
      <div class="controls">
        <label for="d-drafter">Drafter</label>
        <select id="d-drafter">${Object.entries(TRY.drafters).map(([k, v]) => `<option value="${k}"${k === 'eagle3' ? ' selected' : ''}>${v}</option>`).join('')}</select>
        <label for="d-k">Guesses per round (K)</label>
        <select id="d-k">${TRY.ks.map((k) => `<option value="${k}"${k === CARD.k ? ' selected' : ''}>${k}</option>`).join('')}</select>
        <label for="d-task">Task (card)</label>
        <select id="d-task"><option value="coding">coding</option><option value="math">math</option><option value="summary">summaries</option></select>
        <div class="out" id="d-out" aria-live="polite"></div>
        <div class="note" id="d-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="d-svg" class="stage" role="img" aria-label="Time per word with the chosen drafter against plain decoding"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const st = tryState({ drafter: $('d-drafter').value, k: +$('d-k').value, task: $('d-task').value });
    const rows = [['Draft step', fmtMs(st.stepS, 3)], ['Round', fmtMs(st.round)], ['Words per round', f2(st.L)], ['Speed-up', times(st.speedup)]];
    $('d-out').innerHTML = rows.map(([kk, v]) => `<div class="metric set"><div class="k">${kk}</div><div class="v">${v}</div></div>`).join('');
    $('d-note').textContent = st.speedup >= 1 ? `Pays: ${f2(st.L)} words per round is above the break-even of ${f2(st.breakEven)}.` : `Loses: ${f2(st.L)} words per round is below the break-even of ${f2(st.breakEven)}.`;
    paint($('d-svg'), () => barsCard('Time per word (floor)', [
      { label: 'plain', v: s.plain, text: fmtMs(s.plain), color: COL.mixed },
      { label: 'with drafter', v: st.perWord, text: fmtMs(st.perWord), color: st.speedup >= 1 ? COL.hit : COL.own },
    ], `${times(st.speedup)}`));
  };
  el.addEventListener('input', update);
  update();
}

export const lesson = {
  id: 'drafting2', number: '5.28', track: 'Track 5: Inference engineering', section: 'E. Shortcuts and controls',
  title: 'Drafting II: EAGLE and multi-token heads',
  summary: `How drafters that read the big model's own hidden states guess better and cost less per step: EAGLE, EAGLE-3 and multi-token prediction, with an EAGLE-3 drafter for Qwen3-8B in vLLM ${VERSION}.`,
  minutes: 20, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.28a Training a drafter for your model', nextHref: '#/5.28a/1',
  metrics: [{ key: 'step', label: 'Draft step' }, { key: 'round', label: 'Round' }, { key: 'be', label: 'Break-even' }],
  legend: [],
  goals: [
    { text: 'Drafting from the big model\'s features', step: 2 },
    { text: 'EAGLE-3 and its drafter for Qwen3-8B', step: 5 },
    { text: 'Where the cost is, and the speed-up', step: 7 },
    { text: 'Multi-token prediction', step: 11 },
  ],
  steps,
  extras: {
    tryit: tryIt,
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./drafting2.py', import.meta.url), 'Rebuild the EAGLE-3 drafter\'s parameter count from Qwen3-8B\'s shape, the bytes one draft step reads, and what each extra guess adds on the card. Change the draft vocabulary and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/drafting2/math.js'),
  },
};
