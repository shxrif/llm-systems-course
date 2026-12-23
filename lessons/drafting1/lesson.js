// Lesson 5.27: drafting without a second model. Every fact comes from ./math.js; no number is typed here
// (tests/check-drafting1.mjs fails if one is).
import {
  story, quiz, say, K, NGRAM, TOY_WINDOW, PRESETS, QWEN, VICUNA, HEADS, MED_T1, MED_V7, MED_BATCH, LOOKAHEAD, SUFFIX, FORMULA, CONFIG_NGRAM, VERSION, SOURCES, CHECKED,
  WORK, DEEPER, CAT, toWords, lookupRun, perWord, fmtInt, fmtMs, fmtGB, fmtB, fmtM, times, pct,
} from './math.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { t2 } from '../paged-attention/lesson.js';
import { place, textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (draft, round, be) => ({ draft: metric(draft, 'drafting per round'), round: metric(round, 'round (floor)'), be: metric(be, 'break-even words per round') });
const chipDrafter = chips(fmtMs(s.r.draft), fmtMs(s.r.total), (s.r.total / s.plain).toFixed(2));
const chipLookup = chips('near zero', fmtMs(s.check), (s.check / s.plain).toFixed(2));
const chipMedusa = chips(fmtMs(s.q.readS), fmtMs(s.q.round), s.q.breakEven.toFixed(2));
const none = chips('—', '—', '—');

// The words of a text with the matched key and the proposal marked.
function lookupCard(title, words, match, draft, hero) {
  const W = 420, rowH = 24, perRow = 7, rows = Math.ceil(words.length / perRow);
  const H = 44 + rows * rowH + 34 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  words.forEach((w, i) => {
    const r = Math.floor(i / perRow), c = i % perRow, x = 14 + c * 56, y = 52 + r * rowH;
    const inKey = i >= words.length - match.n, inSrc = i >= match.pos && i < match.pos + match.n, follows = i >= match.pos + match.n && i < match.pos + match.n + draft.length;
    const cls = inKey ? 'num' : inSrc ? 'num' : follows ? '' : 'muted';
    inner += t2(x, y, w, { size: 14, weight: inKey || inSrc || follows ? 700 : 400, cls });
  });
  inner += t2(14, 52 + rows * rowH + 18, `proposal: ${draft.join(' ')}`, { size: 14, weight: 700 });
  return place(W, H, inner, hero);
}

const steps = [
  {
    short: 'Second model', chapter: 'problem', title: 'Can we draft without a second model?',
    body: [
      `<p>In lesson 5.25 a small model, Qwen3-0.6B, drafted for Qwen3-8B. It works, but it is a second model: its weights sit next to the big ones, it keeps its own KV cache, and its ${K} steps add at least ${fmtMs(s.r.draft)} to every round (lesson 5.26 showed that this is what makes speculation lose at high load).</p>`,
      `<p>Two ideas remove the second model. Lookup copies the guess from text the request has already seen. Medusa adds extra output layers, heads, to the big model itself. Both feed the same check and the same keep-or-redraw rule of lesson 5.25; only the source of the guesses changes.</p>`,
      `<p>This lesson builds both, counts what each really costs, and says which ones vLLM ${VERSION} can run. The numbers listed at a step show a drafter's round on our floor and its break-even: the round time over one plain step, the words a round must give to beat plain decoding (lesson 5.26).</p>`,
    ],
    callout: { kind: 'insight', text: 'The check and the rule stay the same; only where the guesses come from changes.' },
    changes: [['+', `drafter: ${fmtMs(s.r.draft)} a round`]], metrics: chipDrafter,
    scene: () => textCard('Where guesses can come from', [
      'a second, small model (lesson 5.25)',
      'text the request has seen (lookup)',
      'extra heads on the big model (Medusa)',
      'all checked the same way',
    ], 'same check, new source'),
  },
  {
    short: 'Lookup', chapter: 'concept', title: 'Lookup: copy what followed last time',
    body: [
      `<p>Text often repeats itself: code mentions the same names, a summary quotes its source, a list repeats its pattern. Lookup uses that. the docs of TGI (Text Generation Inference, Hugging Face's model server): "${say('tgiIdea')}" "${say('tgiNp')}"</p>`,
      `<p>Take the text "${CAT}". Its last words "${s.catText.slice(-s.cat.match.n).join(' ')}" also appear earlier. The ${K} words that followed them there become the guess: "${s.cat.draft.join(' ')}". No model ran to make it.</p>`,
      `<p>The search runs over a window of key lengths (here ${TOY_WINDOW.min} to ${TOY_WINDOW.max} words): try a long key first, and if it is not found, a shorter one. The guess is only as good as the repeat: if the answer copies the text, many guesses are kept; if it says something new, almost none.</p>`,
    ],
    callout: { kind: 'tip', text: 'Lookup takes the last few words, finds them earlier in the text, and proposes what came next there.' },
    changes: [['+', `guess: ${s.cat.draft.join(' ')}`]], metrics: chipLookup,
    scene: () => lookupCard('Find the last words earlier', s.catText, s.cat.match, s.cat.draft, 'copy what came next'),
  },
  {
    short: 'In vLLM', chapter: 'concept', title: 'N-gram lookup in vLLM',
    body: [
      `<p>vLLM ${VERSION} calls it n-gram speculation: "${say('ngDoc')}" Its example config is ${raw(CONFIG_NGRAM)}, on Qwen3-8B. An n-gram is a run of n tokens; prompt_lookup_min and prompt_lookup_max set the shortest and longest key.</p>`,
      `<p>If you set neither, both are ${NGRAM.max} (${code('ngMinDef')}, ${code('ngMaxDef')}), with the comment "${say('ngTodo')}" If you set only one, the other copies it (${code('ngCopy')}), so the docs' example looks only for keys of exactly ${NGRAM.docMax} tokens (our reading of the code), with no fall-back to shorter keys; the toy above tried a range.</p>`,
      `<p>When several places match, the GPU scan prefers the longest key and then the latest place. It searches the request's whole history, prompt and answer so far (${code('ngHistory')}; our reading), so repeats inside the answer count too.</p>`,
    ],
    callout: { kind: 'tip', text: `Defaults: keys of exactly ${NGRAM.max} tokens. Setting only the max fixes the key length to it.` },
    changes: [['+', 'method "ngram"']], metrics: chipLookup,
    scene: () => tableCard('vLLM n-gram settings', [['setting', 14, 'start'], ['value', 406, 'end']], [
      ['neither set', `min = max = ${NGRAM.max}`],
      ['only max set', 'min = max'],
      ['several matches', 'longest, then latest'],
      ['searched', 'prompt + answer so far'],
    ], 'longest, latest match'),
  },
  {
    short: 'A miss', chapter: 'concept', title: 'When nothing matches',
    body: [
      `<p>Often the last words appear nowhere earlier. vLLM still fills all ${K} slots and checks them: "${say('ngInvalidA')} ${say('ngInvalidB')}" Hugging Face's version stops instead: "${say('hfNoModel')}"</p>`,
      `<p>Alone on the GPU, a missed round costs about one plain step (the check of ${K + 1} tokens costs ${fmtMs(s.check)} on our floor, the same as one word) and still gives one word, so little is lost. With many requests in a step, those extra rows are real work (lesson 5.26).</p>`,
      `<p>Is a lookup guess exact? It has no probabilities, so it is a guess with all its weight on one word. vLLM treats its own draft models the same way by default (lesson 5.25: the drafter proposes its top word, and its probabilities count as one-hot). The rule keeps it with the big model's own chance for that word and redraws from the rest. The output is still exactly the big model's.</p>`,
    ],
    callout: { kind: 'warn', text: 'A miss still costs a check in vLLM; alone on the GPU that is nearly free, under load it is not.' },
    changes: [['~', 'miss: check anyway']], metrics: chipLookup,
    scene: () => textCard('No match found', [
      'vLLM: fill slots with the last word',
      'check them anyway, reject as usual',
      'Hugging Face: normal decoding',
      'either way: the big model\'s text',
    ], 'a miss still checks'),
  },
  {
    short: 'When it pays', chapter: 'concept', title: 'When lookup pays',
    body: [
      `<p>A lookup round costs one check, ${fmtMs(s.check)} on our floor (we take the scan as free; it is not measured here). So with L words per round a word costs ${fmtMs(s.check)} ÷ L. For L of ${s.lookupTable.map((x) => x.L).join(', ')}: ${s.lookupTable.map((x) => fmtMs(x.lookup)).join(', ')} per word. The small drafter of lesson 5.25 needs ${fmtMs(s.r.total)} ÷ L: ${s.lookupTable.map((x) => fmtMs(x.drafter)).join(', ')}. At the same L, lookup is always cheaper; the question is how large L gets.</p>`,
      `<p>A toy run on three made-up requests (words stand in for tokens; the "model" writes a fixed answer; keys of ${TOY_WINDOW.min} to ${TOY_WINDOW.max} words): ${Object.values(PRESETS).map((p, i) => `${p.label}: ${Object.values(s.runs)[i].perRound.toFixed(2)} words per round`).join('; ')}. With vLLM's default key of exactly ${NGRAM.max} words: ${Object.values(PRESETS).map((p, i) => `${Object.values(s.runs5)[i].perRound.toFixed(2)}`).join(', ')}. The numbers follow from how we wrote the texts: the edit and the summary copy their prompts, the prose copies nothing.</p>`,
      `<p>The toy only shows the mechanism; the docs say the same in words. Hugging Face: "${say('hfSuits')}" TGI: "${say('tgiBest')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Lookup is almost free per round; it pays exactly as much as the answer repeats text it has seen.' },
    changes: [['+', `toy: edit ${s.runs.edit.perRound.toFixed(2)}, prose ${s.runs.prose.perRound.toFixed(2)} words per round`]], metrics: chipLookup,
    scene: () => barsCard('Words per round, toy (made-up texts)', Object.entries(PRESETS).map(([k, p]) => ({ label: p.label.split(' ')[0].toLowerCase(), v: s.runs[k].perRound, text: s.runs[k].perRound.toFixed(2), color: s.runs[k].perRound > 1 ? COL.hit : COL.own })), 'copying is what pays'),
  },
  {
    short: 'Suffix', chapter: 'concept', title: 'Suffix decoding: lookup across requests',
    body: [
      `<p>vLLM also ships suffix decoding, built on the same GPU lookup. "${say('sufIdea')}" "${say('sufGood')}"</p>`,
      `<p>Its matches can be up to ${SUFFIX.depth} tokens long (suffix_decoding_max_tree_depth), finished responses are kept in a corpus of ${fmtInt(SUFFIX.corpus)} tokens, and it proposes ${SUFFIX.k} tokens by default. As with n-gram, a request with no match still has all its slots verified: "${say('sufMiss')}"; the docs offer adaptive verification for busy servers.</p>`,
      `<p>One warning matters for shared servers: "${say('sufShared')}" So a fast answer can hint that someone else asked something similar. "${say('sufOff')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Suffix decoding learns from other requests\' answers; on a shared server, that shows in timing unless you turn the corpus off.' },
    changes: [['+', 'method "suffix"']], metrics: chipLookup,
    scene: () => textCard('Suffix decoding', [
      `matches up to ${SUFFIX.depth} tokens`,
      'also searches earlier answers',
      'picks the most frequent continuation',
      'shared corpus: a timing hint',
    ], 'lookup with memory'),
  },
  {
    short: 'Medusa', chapter: 'concept', title: 'Medusa: extra heads on the big model',
    body: [
      `<p>Medusa (Cai et al.) keeps the big model and adds K extra output layers, called heads. The normal output layer predicts the next word; head k predicts the word k places after that one, all from the same last hidden state h of the big model. So one forward pass gives a guess for the next word and for K more after it.</p>`,
      `<p>Let d be the model's hidden size and V its vocabulary size. Each head is one feed-forward layer, W1 (d × d) with the SiLU activation (a smooth switch-on curve), plus the input h added back (a residual connection), then a projection W2 (d × V) to the whole vocabulary: ${raw(FORMULA.head)}. W2 starts as a copy of the model's own output layer and W1 as zeros, so the inside gives h back and a new head first predicts what the model would. The authors: "${say('medFive')}"</p>`,
      `<p>There is no second model and no second KV cache: the heads read the hidden state the big model already computed.</p>`,
    ],
    callout: { kind: 'insight', text: 'Medusa heads guess several places ahead from the big model\'s own last hidden state, in the same pass.' },
    changes: [['+', `${HEADS} heads`]], metrics: none,
    scene: () => textCard('One pass, several guesses', [
      'output layer: the next word',
      'first head: the word after that',
      'second head: one place further',
      'all from the same hidden state',
    ], 'heads on the big model'),
  },
  {
    short: 'Head size', chapter: 'concept', title: 'How big a head is',
    body: [
      `<p>A head has ${raw(FORMULA.params)} parameters, and d·V, the vocabulary projection, is most of it. For Qwen3-8B (d = ${fmtInt(QWEN.d)}, V = ${fmtInt(QWEN.V)}) one head is ${fmtM(s.q.perHead)} parameters, ${pct(s.q.vocabShare)} of it the projection. ${HEADS} heads are ${fmtB(s.q.params)} parameters, ${fmtGB(s.q.bytes)} in BF16.</p>`,
      `<p>Our model: the heads' weights are read once per round in BF16, on top of one check of ${K + 1} tokens; their arithmetic and any tree are ignored. Reading them takes ${fmtMs(s.q.readS)} per round on our floor, so a round costs about ${fmtMs(s.q.round)} against ${fmtMs(s.r.total)} with the small drafter. Medusa's own model, Vicuna-7B (v1.5: "${say('medVicunaVersion')}"; d = ${fmtInt(VICUNA.d)}, V = ${fmtInt(VICUNA.V)}), has a vocabulary ${s.vocabRatio.toFixed(2)}× smaller: its ${HEADS} heads are ${fmtGB(s.v.bytes)}, ${fmtMs(s.v.readS)} to read.</p>`,
      `<p>So heads are light only when the vocabulary is small. With Qwen3's, ${HEADS} heads cost nearly as much per round as the small drafter (our floor; we did not run them).</p>`,
    ],
    callout: { kind: 'warn', text: 'A Medusa head is mostly a vocabulary-sized projection: a big vocabulary makes heads heavy.' },
    changes: [['+', `${HEADS} heads: ${fmtGB(s.q.bytes)}`]], metrics: chipMedusa,
    scene: () => barsCard('Read per round to draft (floor)', [
      { label: 'drafter', v: s.r.draft, text: fmtMs(s.r.draft), color: COL.own },
      { label: 'heads (Qwen3)', v: s.q.readS, text: fmtMs(s.q.readS), color: COL.mixed },
      { label: 'heads (Vicuna)', v: s.v.readS, text: fmtMs(s.v.readS), color: COL.hit },
    ], 'the vocabulary decides'),
  },
  {
    short: 'Training', chapter: 'concept', title: 'Training heads',
    body: [
      `<p>Heads must be trained for each model. "${say('medFrozen')}" Medusa-1 leaves the model's weights unchanged; the paper says it enables "lossless inference acceleration". Whether a run is exact still depends on the acceptance rule (next step). Medusa-2 changes the model's weights too.</p>`,
      `<p>The data matters. TGI's guide: "${say('tgiDomain')}" Trained on very different data, "${say('tgiOut')}" When no matching data exists, the paper has the model write its own answers to seed prompts and trains on those (self-distillation).</p>`,
      `<p>Lookup needs no training at all; that is its main advantage.</p>`,
    ],
    callout: { kind: 'tip', text: 'Train heads on data like your production traffic; out-of-domain heads barely help.' },
    changes: [['+', 'train per model']], metrics: chipMedusa,
    scene: () => tableCard('Two ways to train', [['recipe', 14, 'start'], ['model weights', 406, 'end']], [
      ['Medusa-1', 'frozen'],
      ['Medusa-2', 'trained too'],
    ], 'train heads per model'),
  },
  {
    short: 'Not exact', chapter: 'concept', title: 'Trees and typical acceptance',
    body: [
      `<p>Medusa checks several guesses per place at once: the top few words of each head form a tree, and one pass checks every branch with a custom attention mask. vLLM ${VERSION} checks one chain of guesses; its config has no tree setting (our reading of the config).</p>`,
      `<p>The paper also offers a different acceptance rule: "${say('medOption')}" and tests it on its own. "${say('medTypicalA')}" Typical acceptance keeps a guess when the big model gives it a high enough chance, compared with a threshold that depends on how spread out the model's probabilities are. That is not the rule of lesson 5.25, so with sampling the output is no longer exactly the model's. The EAGLE paper says so: "${say('egNotLossless')}"</p>`,
      `<p>With greedy decoding, or with the exact rule, the output stays the model's.</p>`,
    ],
    callout: { kind: 'warn', text: 'Medusa\'s typical acceptance trades exactness for speed when sampling; the exact rule keeps the model\'s output.' },
    changes: [['~', 'typical acceptance: not exact']], metrics: chipMedusa,
    scene: () => tableCard('Two acceptance rules', [['rule', 14, 'start'], ['sampling output', 406, 'end']], [
      ['keep-or-redraw (5.25)', 'exactly the model\'s'],
      ['typical acceptance', 'not exact'],
    ], 'check which rule ran'),
  },
  {
    short: 'Results', chapter: 'concept', title: 'What Medusa measured, and where it runs',
    body: [
      `<p>On Vicuna-7B: "${say('medVicuna')}" The paper defines "${say('medRate')}" and the overhead as the step time "${say('medOverhead')}" Then "${say('medRel')}" Its headline numbers come from Medusa-2 training with trees of guesses. Table 1 for Medusa-2: ${s.medRatio.map((x) => `${x.model} ${x.rate} ÷ ${x.overhead} = ${x.ratio.toFixed(2)} (table ${times(x.speedup)})`).join('; ')}.</p>`,
      `<p>Two rows differ from rate ÷ overhead by up to two hundredths; the paper does not say why. All at one request at a time: "${say('medBatchOne')}" Their simulation adds: "${say('medBatchBig')}"</p>`,
      `<p>Where can you run it? TGI loads Medusa heads. vLLM ${VERSION}'s list of methods has ngram, draft_model, suffix and the EAGLE-type names, and no Medusa; its code has no Medusa file. We found no Medusa heads for Qwen3-8B on the Hugging Face Hub. For our chat, Medusa is a design to understand, not one to deploy.</p>`,
    ],
    callout: { kind: 'tip', text: 'Speed-up = words per step ÷ step-time overhead: the same trade as every drafter.' },
    changes: [['~', `${MED_T1[0].rate} ÷ ${MED_T1[0].overhead} ≈ ${s.medRatio[0].ratio.toFixed(2)} (table ${times(MED_T1[0].speedup)})`]], metrics: chipMedusa,
    scene: () => tableCard('Medusa-2, Table 1', [['model', 14, 'start'], ['words/step', 230, 'end'], ['overhead', 320, 'end'], ['speed-up', 406, 'end']],
      MED_T1.map((x) => [x.model, String(x.rate), String(x.overhead), times(x.speedup)]), 'speed-up = rate ÷ overhead'),
  },
  {
    short: 'Lookahead', chapter: 'concept', title: 'Lookahead: guessing with the big model alone',
    body: [
      `<p>A third idea uses no drafter and no heads: let the big model guess a whole block of future words at once and refine the guesses (Jacobi decoding). Its authors found that plain Jacobi decoding does not help: "${say('laJacobi')}"</p>`,
      `<p>Lookahead decoding keeps the useful runs those guesses produce in a pool and checks them later. Its settings: W, how far ahead it guesses; N, the length of the runs it keeps; G, how many runs it checks per step. "${say('laFlops')}" With its good setting for a 7B model (W = G = ${LOOKAHEAD.W}, N = ${LOOKAHEAD.N}, on A100s) that is ${fmtInt(s.lookaheadTokens)} input tokens per step: the authors say "${say('laBound')}".</p>`,
      `<p>On our floor, one request alone on an H100 could take that many tokens in a step for about the cost of one (lesson 5.25). The cost shows once other requests share the GPU (our reading). vLLM ${VERSION} does not ship it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Lookahead feeds many guessed tokens into every step; that is cheap only while the GPU has idle arithmetic.' },
    changes: [['+', `${fmtInt(s.lookaheadTokens)} input tokens a step`]], metrics: none,
    scene: () => textCard('Lookahead decoding', [
      'the big model guesses a block',
      'useful runs are kept in a pool',
      'checked like any guess',
      `${fmtInt(s.lookaheadTokens)} input tokens per step (7B)`,
    ], 'more work, fewer steps'),
  },
  {
    short: 'Compare', chapter: 'result', title: 'Three ways to draft, side by side',
    body: [
      `<p>On our floor, for the chat of lesson 5.25: the small drafter costs ${fmtMs(s.r.total)} a round and needs more than ${(s.r.total / s.plain).toFixed(2)} words per round to pay; lookup costs about ${fmtMs(s.check)} and pays from the first kept guess; ${HEADS} Medusa heads on Qwen3-8B would cost ${fmtMs(s.q.round)} and need ${s.q.breakEven.toFixed(2)}. How many words each actually gives depends on the text and must be measured.</p>`,
      `<p>vLLM's docs rank methods qualitatively: "${say('rdQual')}" Its rows include ${code('rdTable')} and ${code('rdEagle')}</p>`,
      `<p>Lookup is the first thing to try when answers copy their input. When they do not, lesson 5.28 covers drafters that read the big model's own features: EAGLE and multi-token prediction, which vLLM's table rates as high gain.</p>`,
    ],
    callout: { kind: 'insight', text: 'No method removes the cost of guessing: lookup makes it nearly free but depends on repeats; heads and drafters cost a fraction of a step.' },
    changes: [['+', 'drafter, lookup, heads compared']], metrics: none,
    scene: () => tableCard('Per round, on our floor', [['method', 14, 'start'], ['drafting', 230, 'end'], ['round', 320, 'end'], ['break-even', 406, 'end']], [
      ['small drafter', fmtMs(s.r.draft), fmtMs(s.r.total), (s.r.total / s.plain).toFixed(2)],
      ['lookup', 'near zero', fmtMs(s.check), (s.check / s.plain).toFixed(2)],
      [`${HEADS} heads (Qwen3)`, fmtMs(s.q.readS), fmtMs(s.q.round), s.q.breakEven.toFixed(2)],
    ], 'cheaper guessing, other limits'),
  },
];

// ---------- Try it ---------------------------------------------------------------

function tryIt(el) {
  const keys = Object.keys(PRESETS);
  el.innerHTML = `<h2>Try it: how much does your text repeat?</h2>
    <p class="lead">Lookup drafts ${K} words from the prompt and the answer so far, the "model" writes the answer below word by word, and each round keeps the matching guesses plus one word. Edit either text. Words stand in for tokens.</p>
    <div class="try-grid">
      <div class="controls">
        <label for="l-preset">Example</label>
        <select id="l-preset">${keys.map((k) => `<option value="${k}">${PRESETS[k].label}</option>`).join('')}</select>
        <label for="l-prompt">Prompt</label>
        <textarea id="l-prompt" rows="4" spellcheck="false"></textarea>
        <label for="l-answer">Answer the model writes</label>
        <textarea id="l-answer" rows="3" spellcheck="false"></textarea>
        <div class="out" id="l-out" aria-live="polite"></div>
        <div class="note" id="l-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="l-svg" class="stage" role="img" aria-label="Time per word with lookup, against plain decoding and the small drafter"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const load = () => { const p = PRESETS[$('l-preset').value]; $('l-prompt').value = p.prompt; $('l-answer').value = p.answer; };
  const update = () => {
    const prompt = toWords($('l-prompt').value), answer = toWords($('l-answer').value);
    if (!answer.length) { $('l-out').innerHTML = ''; $('l-note').textContent = 'Write an answer to run the lookup.'; return; }
    const r = lookupRun(prompt, answer);
    const rows = [['Rounds', fmtInt(r.rounds)], ['Words per round', r.perRound.toFixed(2)], ['Per word, lookup', fmtMs(perWord.lookup(r.perRound))]];
    $('l-out').innerHTML = rows.map(([kk, v]) => `<div class="metric set"><div class="k">${kk}</div><div class="v">${v}</div></div>`).join('');
    $('l-note').textContent = r.perRound > 1 ? 'The answer repeats text the request has seen, so lookup guesses are kept.' : 'Nothing repeats: every round gives one word, the same as plain decoding.';
    paint($('l-svg'), () => barsCard('Time per word (floor)', [
      { label: 'plain', v: s.plain, text: fmtMs(s.plain), color: COL.mixed },
      { label: 'lookup', v: perWord.lookup(r.perRound), text: fmtMs(perWord.lookup(r.perRound)), color: COL.hit },
    ], `${r.perRound.toFixed(2)} words per round`));
  };
  $('l-preset').addEventListener('change', () => { load(); update(); });
  el.addEventListener('input', (e) => { if (e.target.id !== 'l-preset') update(); });
  load(); update();
}

export const lesson = {
  id: 'drafting1', number: '5.27', track: 'Track 5: Inference engineering', section: 'E. Shortcuts and controls',
  title: 'Drafting I: n-gram and Medusa',
  summary: `How lookup and extra heads draft without a second model, what each costs per round on our floor, when lookup pays, and which methods vLLM ${VERSION} can run.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.28 Drafting II: EAGLE and multi-token heads', nextHref: '#/5.28/1',
  metrics: [{ key: 'draft', label: 'Drafting' }, { key: 'round', label: 'Round' }, { key: 'be', label: 'Break-even' }],
  legend: [],
  goals: [
    { text: 'Lookup, and n-gram drafting in vLLM', step: 2 },
    { text: 'When lookup pays, and suffix decoding', step: 5 },
    { text: 'Medusa heads and what they cost', step: 7 },
    { text: 'Exactness, results, and the comparison', step: 10 },
  ],
  steps,
  extras: {
    tryit: tryIt,
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./drafting1.py', import.meta.url), 'The lookup proposer as vLLM v0.34.0 picks its match, a toy run on three texts, and the size of Medusa heads for two vocabularies. Change the texts or the head count and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/drafting1/math.js'),
  },
};
