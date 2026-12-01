// Lesson 5.25: speculative decoding. Every fact comes from ./math.js; no number is typed here
// (tests/check-specdec.mjs fails if one is).
import {
  story, quiz, say, tryState, tryNote, CHAT, K, MIN_WORDS, VOCAB, DRAFT, WORDS, P_BIG, Q_DRAFT, GREEDY, ALL_MATCH, DRAWS, TRY, FORMULA, CONFIG, METRICS,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, fmtMs, times, pr2, pts,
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
const quoted = (ws) => ws.map((w) => `"${w}"`).join(', ');

// ---------- cards ----------------------------------------------------------------

// Two distributions side by side, one row per word: the big model's p and the drafter's q (or any two).
function twoBars(title, rows, hero, labels = ['p (big)', 'q (draft)']) {
  const W = 420, H = 44 + 26 + rows.length * 34 + 6, x0 = 110, span = 120, most = Math.max(...rows.flatMap((r) => [r.a, r.b]), 0.01);
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  inner += t2(x0, 56, labels[0], { size: 14, cls: 'muted' }) + t2(x0 + span + 30, 56, labels[1], { size: 14, cls: 'muted' });
  rows.forEach((r, i) => {
    const y = 66 + i * 34;
    inner += t2(14, y + 16, r.label, { size: 14 });
    [[r.a, x0, COL.own], [r.b, x0 + span + 30, COL.hit]].forEach(([v, x, col]) => {
      const w = Math.max(2, (span - 40) * (v / most));
      inner += `<rect class="bar" x="${x}" y="${y + 3}" width="${w.toFixed(1)}" height="16" rx="3" fill="${col}"/>` + t2(x + w + 6, y + 16, pr2(v), { size: 14, weight: 700 });
    });
  });
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

const chips = (out, time, per) => ({ out: metric(out, 'words per round'), time: metric(time, 'round time (floor)'), per: metric(per, 'per word (floor)') });
const noChips = chips('—', '—', '—');   // steps about the rule itself, not about time
const plainChips = chips(String(MIN_WORDS), fmtMs(s.one.s), fmtMs(s.one.s));
const greedyChips = chips(String(s.g.out.length), fmtMs(s.r.total), fmtMs(s.r.total / s.g.out.length));
const allChips = chips(String(s.all.out.length), fmtMs(s.r.total), fmtMs(s.r.total / s.all.out.length));
const pr = s.pr;

const steps = [
  {
    short: 'One word', chapter: 'problem', title: 'One word per trip through the weights',
    body: [
      `<p>A chat runs alone on one H100 with Qwen3-8B. In this lesson a word means one token. Its prompt is ${tokens(CHAT.prompt)} and the answer will be ${tokens(CHAT.answer)}. One of the two papers that introduced the method puts the problem plainly: "${say('levSerial')}"</p>`,
      `<p>Each step must read all ${s.weightsGB.toFixed(1)} GB of weights from memory to produce one word. By lesson 5.12's floor that takes at least ${fmtMs(s.one.s)}, so the answer takes at least ${(s.answerPlain).toFixed(2)} s. The maths for one token is tiny next to that: it would take ${pct(s.mathShare, 1)} of the step's time. The GPU's arithmetic units mostly wait (lessons 5.3 and 5.12).</p>`,
      `<p>Speculative decoding uses that idle arithmetic. A small model guesses several words ahead, and the big model checks all the guesses in one step; a guess and its check together we call a round. That paper's claim: "${say('levNoChange')}". This lesson shows how the check works, and why every word still comes with exactly the big model's probabilities (with greedy decoding, where the model always takes its top word, the very same text).</p>`,
    ],
    callout: { kind: 'warn', text: 'Alone on a GPU, writing one word means reading every weight once: the memory, not the maths, sets the pace.' },
    changes: [['+', `${fmtMs(s.one.s)} per word`]], metrics: plainChips,
    scene: () => textCard('One decode step, alone on the GPU', [
      `read the weights: ${s.weightsGB.toFixed(1)} GB`,
      `floor: ${fmtMs(s.one.s)} for one word`,
      `maths: ${pct(s.mathShare, 1)} of that time`,
    ], `${fmtMs(s.one.s)} per word`),
  },
  {
    short: 'Checking', chapter: 'concept', title: 'Checking six words costs the same as writing one',
    body: [
      `<p>Give the big model ${K + 1} tokens in one step instead of one. It still reads the weights once; only the maths grows. Our floor for ${K + 1} tokens is ${fmtMs(s.six.s)}, against ${fmtMs(s.one.s)} for one (×${s.r.verifyRatio.toFixed(3)}). For this chat, a step could take ${fmtInt(s.free)} tokens before the maths, not the reading, would set its time.</p>`,
      `<p>One step over several tokens gives, for each of them, the big model's probabilities for the word that comes next. That is how a prompt is read in prefill (lesson 5.11). So if someone hands the big model ${K} likely next words, one step tells it, at each place, what it would have written there.</p>`,
      `<p>The two papers that introduced the method build on this. Leviathan et al.: "${say('levMemory')}" Chen et al. (their draft model is our drafter, their target model our big model): "${say('chenScore')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'When reading the weights sets the pace, a step over a few tokens costs about the same as a step over one.' },
    changes: [['+', `${K + 1} tokens: ${fmtMs(s.six.s)}`]], metrics: plainChips,
    scene: () => barsCard('One step of the big model (floor)', [
      { label: 'one token', v: s.one.s, text: fmtMs(s.one.s), color: COL.own },
      { label: `${K + 1} tokens`, v: s.six.s, text: fmtMs(s.six.s), color: COL.hit },
    ], 'same reading, same time'),
  },
  {
    short: 'Guess', chapter: 'concept', title: 'A small model guesses, the big one checks',
    body: [
      `<p>Where do the guesses come from? From a much smaller model, the drafter, which writes ${K} words one after another. vLLM ${VERSION}'s own example pairs these two models: ${code('exTarget')} with ${code('exModel')} and ${code('exK')}. The drafter's file is ${s.draftGB.toFixed(2)} GB, but it stores the output layer twice (our count from its config); a step reads ${s.draftReadGB.toFixed(2)} GB of weights, so it takes at least ${fmtMs(s.draftStep.s)}.</p>`,
      `<p>Then the big model runs once over the last word plus the ${K} guesses. It returns ${K + 1} sets of probabilities: one for each guess's place, and one more for the place after the last guess. Hugging Face's docs say it in one line: "${say('hfOnePass')}" The two models must split text the same way: "${say('hfTok')}"</p>`,
      `<p>What remains is the decision: which guesses to keep. The next steps give the rule, first for greedy decoding (always take the top word), then for sampling.</p>`,
    ],
    callout: { kind: 'tip', text: `Draft ${K} words with a small model, then let the big model score all of them in one step.` },
    changes: [['+', `drafter: ${K} × ${fmtMs(s.draftStep.s)}`]], metrics: chips('—', fmtMs(s.r.total), '—'),
    scene: () => textCard('One round', [
      `drafter writes ${K} guesses, one at a time`,
      `big model: one step over all ${K}`,
      `out: ${K + 1} sets of probabilities`,
      'then decide which guesses to keep',
    ], 'guess, then check'),
  },
  {
    short: 'Greedy', chapter: 'concept', title: 'Greedy: keep guesses while they match',
    body: [
      `<p>With greedy decoding the big model always writes its top word. So the check is simple: compare each guess with the big model's top word at that place. vLLM's kernel: "${say('kGreedy')}"</p>`,
      `<p>An example (made-up words). After "${GREEDY.prefix}", the drafter guesses ${quoted(GREEDY.draft)}. The big model's top words at those places are ${quoted(s.targetShown)}. The first ${s.g.accepted} match. At the next place the guess "${GREEDY.draft[s.g.accepted]}" is wrong, so the big model's own word "${s.g.out[s.g.accepted]}" is used instead.</p>`,
      `<p>The guess after that is thrown away: the drafter made it after a word that is now gone, and the big model's probability there was computed after that same wrong word. By our floor, the round gives ${s.g.out.length} words for at least ${fmtMs(s.r.total)}, against at least ${fmtMs(s.one.s)} for one word without guessing.</p>`,
    ],
    callout: { kind: 'insight', text: 'Keep guesses up to the first mismatch; there, take the big model\'s own word; drop everything after.' },
    changes: [['+', `${s.g.out.length} words in one round`]], metrics: greedyChips,
    scene: () => tableCard('Five guesses, one check', [['guess', 14, 'start'], ['big model', 240, 'start'], ['kept?', 406, 'end']],
      GREEDY.draft.map((w, i) => [w, GREEDY.target[i], i < s.g.accepted ? 'yes' : i === s.g.accepted ? 'no' : 'dropped']), `${s.g.out.length} words this round`, s.g.accepted),
  },
  {
    short: 'Bonus', chapter: 'concept', title: 'The bonus word',
    body: [
      `<p>If all ${K} guesses match, the check still has one more set of probabilities: the big model's choice for the place after the last guess. That word comes free. With the drafter guessing ${quoted(ALL_MATCH.draft)}, the round gives ${s.all.out.length} words: the ${K} guesses and "${s.all.out[K]}".</p>`,
      `<p>So a round always gives at least one word, the big model's own, and at most ${K + 1}, as the paper's algorithm says. vLLM's kernel handles that last place this way: "${say('kBonus')} ${say('kBonusB')}"</p>`,
      `<p>With greedy decoding the result is the big model's greedy text, word for word: every kept guess equals its top word, and every other word is its top word. vLLM's docs say it is validated with greedy-equality tests, a kind that "${say('vGreedyTest')}" without it.</p>`,
    ],
    callout: { kind: 'tip', text: `A round gives between one word and ${K + 1}: never fewer than plain decoding's single word.` },
    changes: [['+', `${s.all.out.length} words when all match`]], metrics: allChips,
    scene: () => barsCard('Words from one round', [
      { label: 'none kept', v: MIN_WORDS, text: String(MIN_WORDS), color: COL.own },
      { label: `${s.g.accepted} kept`, v: s.g.out.length, text: String(s.g.out.length), color: COL.mixed },
      { label: 'all kept', v: s.all.out.length, text: String(s.all.out.length), color: COL.hit },
    ], `${MIN_WORDS} to ${K + 1} words`),
  },
  {
    short: 'Sampling', chapter: 'concept', title: 'Sampling: matching the top word is not enough',
    body: [
      `<p>Most chats sample: the next word is drawn at random from the model's probabilities, often after a temperature (lesson 5.5). Now there is no single right word to compare with. If we kept only guesses equal to the big model's top word, we would always write its top word, and sampling would be gone.</p>`,
      `<p>A toy example with made-up numbers. After "The sky is", the big model gives the next word the probabilities p: ${WORDS.map((w, i) => `${w} ${pr2(P_BIG[i])}`).join(', ')}. The drafter's are q: ${WORDS.map((w, i) => `${w} ${pr2(Q_DRAFT[i])}`).join(', ')}. The drafter likes "${WORDS[1]}" too much and "${WORDS[0]}" too little.</p>`,
      `<p>We need a rule that keeps the drafter's guess often, and still produces each word with exactly the big model's chance.</p>`,
    ],
    callout: { kind: 'warn', text: 'When the big model samples, the check must reproduce its probabilities, not just its top word.' },
    changes: [['+', 'two distributions: p and q']], metrics: noChips,
    scene: () => twoBars('Next word after "The sky is"', WORDS.map((w, i) => ({ label: w, a: P_BIG[i], b: Q_DRAFT[i] })), 'p (big) and q (drafter)'),
  },
  {
    short: 'Keep?', chapter: 'concept', title: `Keep a guess with chance ${FORMULA.acceptShort}`,
    body: [
      `<p>The rule from both papers (the general form; vLLM's default drafter is a special case, four steps on): draw the guess from q as usual. If the big model likes that word at least as much (p ≥ q), keep it. If it likes it less, keep it only with chance p/q. In one line: keep with chance ${raw(FORMULA.accept)}.</p>`,
      `<p>For our words: "${WORDS[0]}" is kept every time (${pr2(P_BIG[0])} ≥ ${pr2(Q_DRAFT[0])}); "${WORDS[1]}" ${pct(pr[1].keep)} of the time (${pr2(P_BIG[1])} / ${pr2(Q_DRAFT[1])}); "${WORDS[2]}" always; "${WORDS[3]}" ${pct(pr[3].keep)}. Over all guesses, a guess is kept with chance ${raw(FORMULA.beta)} = ${pct(s.beta)}; the paper calls this β.</p>`,
      `<p>vLLM's kernel does this with one random number u per guess: "${say('kRatio')}" The comment above it names the paper: "${say('kCite')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A guess the big model likes at least as much is always kept; one it likes less is kept in proportion p/q.' },
    changes: [['+', `kept ${pct(s.beta)} of the time`]], metrics: noChips,
    scene: () => tableCard('Chance to keep each guess', [['word', 14, 'start'], ['p', 180, 'end'], ['q', 260, 'end'], ['keep', 406, 'end']],
      pr.map((x) => [x.word, pr2(x.p), pr2(x.q), pct(x.keep, 0)]), `kept ${pct(s.beta)} of the time`, 1),
  },
  {
    short: 'Leftover', chapter: 'concept', title: 'On a rejection, draw from the leftover',
    body: [
      `<p>When a guess is turned down, the big model still needs a word at that place. It is not drawn from p again. Kept guesses already supply each word with chance min(p, q): "${WORDS[0]}" gets ${pr2(pr[0].kept)} of its ${pr2(P_BIG[0])} that way. The leftover is what p still needs, ${raw(FORMULA.residual)}, where norm means scaled to add up to one. vLLM's comment: ${code('kResidual')}.</p>`,
      `<p>For our words, p minus q is positive only for "${WORDS[0]}" (${pr2(P_BIG[0] - Q_DRAFT[0])}) and "${WORDS[2]}" (${pr2(P_BIG[2] - Q_DRAFT[2])}). Scaled to add up to one, the leftover is "${WORDS[0]}" ${pct(s.res[0])} and "${WORDS[2]}" ${pct(s.res[2])}. So after a rejection the word is one the drafter proposes too rarely, never "${WORDS[1]}", which it already proposes too often.</p>`,
      `<p>After a rejection the round ends: guesses after it were made on a word that is gone, just as in the greedy case.</p>`,
    ],
    callout: { kind: 'tip', text: `A rejection redraws from ${FORMULA.residualShort}, scaled: the words the drafter under-proposes.` },
    changes: [['+', `leftover: ${WORDS[0]} ${pct(s.res[0], 0)}, ${WORDS[2]} ${pct(s.res[2], 0)}`]], metrics: noChips,
    scene: () => twoBars('After a rejection', WORDS.map((w, i) => ({ label: w, a: P_BIG[i], b: s.res[i] })), 'draw from what q misses', ['p (big)', 'leftover']),
  },
  {
    short: 'Exactly p', chapter: 'concept', title: 'Why the result is exactly the big model\'s',
    body: [
      `<p>Count where each word can come from. Kept guesses give a word x with chance ${raw(FORMULA.keptPart)}. A rejection happens the rest of the time, one minus β = ${pct(s.rejected)}, and then gives x with its leftover share. Add the two: ${raw(FORMULA.sum)}.</p>`,
      `<p>For our words: "${WORDS[0]}" ${pr2(pr[0].kept)} + ${pr2(pr[0].fixed)} = ${pr2(pr[0].total)}; "${WORDS[1]}" ${pr2(pr[1].kept)} + ${pr2(pr[1].fixed)} = ${pr2(pr[1].total)}; "${WORDS[2]}" ${pr2(pr[2].kept)} + ${pr2(pr[2].fixed)} = ${pr2(pr[2].total)}; "${WORDS[3]}" ${pr2(pr[3].kept)} + ${pr2(pr[3].fixed)} = ${pr2(pr[3].total)}. Each total is p. The paper's appendix proves it for any p and q: "${say('levProof')}" Chen et al. call it "${say('chenRule')}"</p>`,
      `<p>We also drew ${fmtInt(DRAWS)} words by the rule (the Python cell below does the same). The shares came out ${s.sim.share.map((x, i) => `${WORDS[i]} ${pct(x)}`).join(', ')}; the largest gap from p, ${pts(s.simGap)}, is noise from drawing (one run).</p>`,
    ],
    callout: { kind: 'insight', text: 'Kept guesses supply min(p, q) of each word; the leftover supplies the rest of p. Together: exactly p.' },
    changes: [['+', 'kept + leftover = p']], metrics: noChips,
    scene: () => tableCard('Where each word comes from', [['word', 14, 'start'], ['kept', 230, 'end'], ['leftover', 320, 'end'], ['total', 406, 'end']],
      pr.map((x) => [x.word, pr2(x.kept), pr2(x.fixed), pr2(x.total)]), 'total = p, every word'),
  },
  {
    short: 'A chain', chapter: 'concept', title: `${K} guesses in a row`,
    body: [
      `<p>With ${K} guesses the rule runs place by place. At place one, the guess is tested against the big model's probabilities after the real text. At place two, against its probabilities after the real text and the first guess, which is now real because it was kept. And so on.</p>`,
      `<p>At the first rejection, a word is drawn from the leftover at that place and the round stops; the remaining guesses are dropped. If no guess is rejected, the bonus word is drawn from the big model's probabilities after the last guess. Either way the round gives between one and ${K + 1} words, as in the paper's algorithm.</p>`,
      `<p>A side note on vLLM ${VERSION}: the scheduler gives a speculating request its pending guesses plus one token, up to ${K + 1}; one branch pads new decode requests to exactly that (${code('schedPad')}; "${say('schedPadWhy')}" … cudagraph). The big model writes key and value entries for all of them. After the check, "${say('schedRollbackDoc')}" by the number rejected (${code('schedRollback')}), so the places of dropped guesses are written over in the next step (our reading of scheduler.py).</p>`,
      `<p>The papers prove that each word then comes from the right distribution given the words before it, so the whole text does too. Greedy decoding is a special case: "${say('levArgmax')}" With p all on the top word, ${raw(FORMULA.acceptShort)} is one for the top word and zero for any other, and the leftover is the top word alone. So the rule becomes "keep while it matches, else write the top word".</p>`,
    ],
    callout: { kind: 'tip', text: 'The test runs left to right; the first rejection ends the round with a word from the leftover.' },
    changes: [['+', 'test, test, … until a rejection']], metrics: chips(`${MIN_WORDS}–${K + 1}`, '—', '—'),
    scene: () => textCard(`A round of ${K} guesses`, [
      'first place: keep or redraw',
      'next place: the same, after it',
      'first redraw ends the round',
      'all kept: add the bonus word',
    ], 'left to right, stop at a no'),
  },
  {
    short: 'vLLM default', chapter: 'concept', title: `What vLLM ${VERSION} does by default`,
    body: [
      `<p>vLLM's drafter does not sample by default: ${code('draftDefault')}. The docs: "${say('draftGreedyDoc')}" So q is one-hot: all its weight on the drafter's top word.</p>`,
      `<p>The rule still works. With q one-hot, a guess x is kept with chance p(x), and the leftover is p with x removed: "${say('kOneHotA')} ${say('kOneHotB')}" In our example the drafter always proposes "${WORDS[1]}"; it is kept ${pct(s.bHot)} of the time, and otherwise the word is drawn from ${WORDS.map((w, i) => (s.resHot[i] ? `${w} ${pct(s.resHot[i])}` : null)).filter(Boolean).join(', ')}. In ${fmtInt(DRAWS)} draws the largest gap from p was ${pts(s.simHotGap)}, noise from drawing (one run).</p>`,
      `<p>The other choice keeps the drafter's full probabilities: "${say('draftProbDoc')}" In our toy, guesses are then kept ${pct(s.beta)} of the time against ${pct(s.bHot)}; that is a typical direction, not a rule. Which is faster for your models is a measurement (lesson 5.26).</p>`,
    ],
    callout: { kind: 'insight', text: 'A drafter that only proposes its top word is still exact: the guess is kept with chance p(x), and the leftover is p without it.' },
    changes: [['~', 'drafter: top word only (default)']], metrics: noChips,
    scene: () => twoBars('Drafter proposes its top word', WORDS.map((w, i) => ({ label: w, a: P_BIG[i], b: s.hot[i] })), `kept ${pct(s.bHot)} of the time`, ['p (big)', 'q one-hot']),
  },
  {
    short: 'On hardware', chapter: 'concept', title: 'Exact in maths, nearly exact on a GPU',
    body: [
      `<p>vLLM's kernel also writes the test with logarithms: "${say('kLog')}" Our reading of why: over a vocabulary of ${fmtInt(VOCAB)} tokens, many probabilities are tiny, and logarithms keep them from rounding to zero.</p>`,
      `<p>vLLM's docs say what "exact" means in practice: "${say('vTheory')}" And: "${say('vBatch')}" Also: "${say('vLogprobs')}" (logprobs: the logarithms of the probabilities of the chosen tokens). Our reading: with speculation on, a greedy answer can still differ from one without it, for the same reasons two plain runs can differ.</p>`,
      `<p>The docs name one lossy verifier, FLy: "${say('vFly')}" The config also has a test mode that ignores p and q: "${say('synthetic')}" The default is the standard rule, the exact one (${code('rejectDefault')}).</p>`,
    ],
    callout: { kind: 'warn', text: 'The rule is exact; floating-point and batch effects can still change rare words, as they can without speculation.' },
    changes: [['~', 'exact up to floating point']], metrics: noChips,
    scene: () => tableCard('What "lossless" covers', [['part', 14, 'start'], ['exact?', 406, 'end']], [
      ['the rule (maths)', 'yes'],
      ['on GPU numbers', 'nearly'],
      ['logprobs', 'not stable'],
      ['FLy, synthetic modes', 'no'],
    ], 'exact rule, real numbers', 0),
  },
  {
    short: 'Cost', chapter: 'result', title: 'What one round costs',
    body: [
      `<p>A round costs ${K} drafter steps (${fmtMs(s.r.draft)}) plus one big step (${fmtMs(s.r.verify)}): ${fmtMs(s.r.total)}, alone on the GPU, by our floor. It gives between one and ${K + 1} words: from ${fmtMs(s.r.best)} per word when all are kept to ${fmtMs(s.r.worst)} when none is, against ${fmtMs(s.one.s)} with no guessing. So, by our floor, a round must give more than ${pr2(s.r.total / s.one.s)} words on average to beat plain decoding. The drafter's real steps are likely longer than its floor (our reading: a small model's short kernels rarely reach full bandwidth), so the real break-even is higher.</p>`,
      `<p>The papers measured the gain on their setups: Leviathan et al. "${say('levSpeed')}" Chen et al. report "${say('chenSpeed')}". vLLM recommends it "${say('vIntro')}" When many requests share a step, the extra tokens are no longer free (lesson 5.3).</p>`,
      `<p>How many guesses are kept on average, and what that does to the speed-up at different loads, is lesson 5.26.</p>`,
    ],
    callout: { kind: 'insight', text: `A round costs about ${times(s.r.total / s.one.s)} a plain step and gives one to ${K + 1} words: it pays only when enough guesses are kept.` },
    changes: [['+', `${fmtMs(s.r.best)} to ${fmtMs(s.r.worst)} per word`]], metrics: chips(`${MIN_WORDS}–${K + 1}`, fmtMs(s.r.total), `${fmtMs(s.r.best)}–${fmtMs(s.r.worst)}`),
    scene: () => barsCard('Time per word (floor)', [
      { label: 'all kept', v: s.r.best, text: fmtMs(s.r.best), color: COL.hit },
      { label: 'no guessing', v: s.one.s, text: fmtMs(s.one.s), color: COL.mixed },
      { label: 'none kept', v: s.r.worst, text: fmtMs(s.r.worst), color: COL.own },
    ], 'pays only if guesses are kept'),
  },
  {
    short: 'Turn on', chapter: 'result', title: 'Turning it on, and reading it',
    body: [
      `<p>In vLLM ${VERSION}, the docs' server example (${code('exServer')}) adds ${raw(CONFIG)}; the same flag works with Qwen3-8B, the big model of their offline example. With the standard rule the big model's probabilities do not change (within the limits two steps back); what changes is how many words each step produces.</p>`,
      `<p>vLLM counts drafted and accepted tokens: ${raw(METRICS.accepted)} over ${raw(METRICS.drafted)} gives the share of guesses kept. Guesses after a rejection count as not kept, so this share is lower than the chance a single guess passes the test; lesson 5.26 sorts the two out. The log line prints "${say('logLine').trim()}" and "${say('meanLen')}": a mean of one means no guess was ever kept.</p>`,
      `<p>In plain Transformers, pass an assistant model to ${raw('generate()')}. One limit: "${say('hfNoBatch')}" Next: when the guesses pay, and how many to make (lesson 5.26).</p>`,
    ],
    callout: { kind: 'tip', text: 'Turn it on with a small drafter that shares the vocabulary, then watch how many guesses are kept.' },
    changes: [['+', 'speculative_config']], metrics: noChips,
    scene: () => textCard('In vLLM', [
      `draft model + ${K} guesses per round`,
      'accepted / drafted = share kept',
      'mean acceptance length: kept + bonus',
      'answers stay the big model\'s',
    ], 'turn on, then measure'),
  },
];

function tokens(n) { return `${fmtInt(n)} tokens`; }

// ---------- Try it ---------------------------------------------------------------

function tryIt(el) {
  el.innerHTML = `<h2>Try it: the rule keeps the big model's choices</h2>
    <p class="lead">The big model's p for the word after "The sky is" stays fixed. Move the drafter's q toward p, or make the drafter propose only its top word, and draw ${fmtInt(TRY.draws)} words by the rule.</p>
    <div class="try-grid">
      <div class="controls">
        <label for="s-mix">How close the drafter is to the big model: <span class="val" id="s-mix-v"></span></label>
        <select id="s-mix">${TRY.mixes.map((m) => `<option value="${m}">${pct(m, 0)}</option>`).join('')}</select>
        <label><input type="checkbox" id="s-greedy" /> drafter proposes only its top word (vLLM's default)</label>
        <div class="out" id="s-out" aria-live="polite"></div>
        <div class="note" id="s-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="s-svg" class="stage" role="img" aria-label="The big model's probabilities and the shares the rule produced"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const st = tryState({ mix: +$('s-mix').value, greedyDraft: $('s-greedy').checked });
    $('s-mix-v').textContent = pct(st.mix, 0);
    const rows = [['Guesses kept', pct(st.beta)], ['Largest gap from p (noise)', pts(st.gap)]];
    $('s-out').innerHTML = rows.map(([kk, v]) => `<div class="metric set"><div class="k">${kk}</div><div class="v">${v}</div></div>`).join('');
    $('s-note').textContent = tryNote(st);
    paint($('s-svg'), () => twoBars(`${fmtInt(TRY.draws)} draws by the rule`, WORDS.map((w, i) => ({ label: w, a: P_BIG[i], b: st.sim.share[i] })), `kept ${pct(st.beta)}`, ['p (big)', 'drawn']));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'specdec', number: '5.25', track: 'Track 5: Inference engineering', section: 'E. Shortcuts and controls',
  title: 'Speculative decoding',
  summary: `How a big model checks a small model's guesses in one step and keeps exactly its own probabilities: the greedy check, the bonus word, the keep-or-redraw rule and why it is exact, as in vLLM ${VERSION}.`,
  minutes: 20, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.26 When speculation pays', nextHref: '#/5.26/1',
  metrics: [{ key: 'out', label: 'Words' }, { key: 'time', label: 'Round' }, { key: 'per', label: 'Per word' }],
  legend: [],
  goals: [
    { text: 'Why checking costs about one step', step: 2 },
    { text: 'The greedy check and the bonus word', step: 4 },
    { text: 'The keep-or-redraw rule, and why it is exact', step: 7 },
    { text: 'What vLLM does, and what a round costs', step: 11 },
  ],
  steps,
  extras: {
    tryit: tryIt,
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./spec_rule.py', import.meta.url), 'The rule in a few lines: draw many words with a drafter and the keep-or-redraw test, and compare the counts with the big model\'s probabilities. Also the greedy check of five guesses. Change p, q or the guesses and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/specdec/math.js'),
  },
};
