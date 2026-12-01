// Lesson 5.26: when speculation pays. Every fact comes from ./math.js; no number is typed here
// (tests/check-specpays.mjs fails if one is).
import {
  story, quiz, say, logShown, tryState, tryNote, K, ALPHA, ALPHAS, CTX, LONG, SIM, TRY, LEV, FORMULA, METRICS, DSD_KEY, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, fmtMs, times, f2, f3, reqs,
} from './math.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (w, c, sp) => ({ words: metric(w, 'words per round'), c: metric(c, 'cost ratio c'), s: metric(sp, 'speed-up (floor)') });
const base = chips(s.words.toFixed(2), f3(s.c1), times(s.s));
const none = chips('—', '—', '—');
const lastB = s.batch[s.batch.length - 1];

const steps = [
  {
    short: 'Is it working?', chapter: 'problem', title: `The log says ${pct(s.shown)}. Is speculation failing?`,
    body: [
      `<p>Lesson 5.25 turned on speculation for the chat on one H100: Qwen3-8B checks ${K} guesses from Qwen3-0.6B per round. A round costs at least ${fmtMs(s.r.total)} and gives between one and ${K + 1} words (a word here is one token). Without guessing, a word costs at least ${fmtMs(s.ownStep)}.</p>`,
      `<p>An example log line prints "${logShown(s.shown)}". Someone reads that as "most guesses fail" and wants to switch it off. This lesson finds what that number means, what speed-up to expect, how many guesses to make, and when speculation really stops paying.</p>`,
      `<p>The answers come from three numbers: α, the chance a single guess passes the test; K, the number of guesses per round; and c, what a drafter step costs next to a big step. Then a fourth: how many requests share the GPU.</p>`,
    ],
    callout: { kind: 'warn', text: 'A low "acceptance rate" in the log does not by itself mean speculation is failing; first find out what the number counts.' },
    changes: [['+', `log: ${pct(s.shown)} accepted`]], metrics: none,
    scene: () => textCard('The question', [
      `round: at least ${fmtMs(s.r.total)}, one to ${K + 1} words`,
      `plain: at least ${fmtMs(s.ownStep)} per word`,
      `log: "acceptance rate" ${pct(s.shown)}`,
      'keep it, tune it, or switch it off?',
    ], 'does it pay?'),
  },
  {
    short: 'α', chapter: 'concept', title: 'α: the chance one guess passes',
    body: [
      `<p>In lesson 5.25 each guess passes the test with some chance; for our toy word it was the sum of min(p, q) over the words. That chance changes from place to place: easy words pass almost always, hard ones rarely. Leviathan et al. average it and call the average α.</p>`,
      `<p>To get a formula, the paper makes a simplifying assumption: every guess passes with the same chance α, independently of the others. Real text breaks this (one hard sentence has several hard words in a row), so the formula is a model, not a promise. We take α = ${f2(ALPHA)} as an example.</p>`,
      `<p>The rule stays exact whatever α is; α only decides how much speed it buys.</p>`,
    ],
    callout: { kind: 'tip', text: 'α is the average chance that one guess passes. The model assumes every guess has that same chance, on its own.' },
    changes: [['+', `α = ${f2(ALPHA)}`]], metrics: none,
    scene: () => textCard('Three numbers decide it', [
      `α: one guess passes (here ${f2(ALPHA)})`,
      `K: guesses per round (here ${K})`,
      'c: drafter step / big step',
      'and how many requests share a step',
    ], `α = ${f2(ALPHA)}`),
  },
  {
    short: 'Words', chapter: 'concept', title: 'How many words a round gives',
    body: [
      `<p>The first guess passes with chance α; the first two both pass with chance α², and so on. A round stops at the first failure and always adds one word of the big model's own. So the chance that exactly n guesses are kept is ${raw(FORMULA.pn)} for n below K, and α^K that all ${K} are.</p>`,
      `<p>Adding up: words per round = ${raw(FORMULA.sum)} = ${raw(FORMULA.words)}, the paper's equation (1). For α = ${f2(ALPHA)} and K = ${K}: ${s.words.toFixed(2)} words. The chances of keeping none, one, … all ${K} are ${s.dist.map((x) => pct(x)).join(', ')}.</p>`,
      `<p>We checked it by simulating ${fmtInt(SIM.rounds)} rounds with that assumption (the Python cell does the same): ${s.sim.mean.toFixed(2)} words per round.</p>`,
    ],
    callout: { kind: 'insight', text: `Words per round = ${FORMULA.sum}: each extra guess adds less, because it needs all the guesses before it to pass.` },
    changes: [['+', `${s.words.toFixed(2)} words per round`]], metrics: chips(s.words.toFixed(2), '—', '—'),
    scene: () => barsCard('Guesses kept in a round', s.dist.map((x, n) => ({ label: `${n} kept`, v: x, text: pct(x), color: n === K ? COL.hit : COL.own })), `${s.words.toFixed(2)} words per round`),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What a round costs: c',
    body: [
      `<p>A round runs the drafter ${K} times and the big model once. Leviathan et al. measure the drafter in units of the big model: c is the time of one drafter step over one big step. They warn that "${say('levCdep')}"</p>`,
      `<p>For our chat, by lesson 5.12's floor, a drafter step takes ${fmtMs(s.draftOne, 3)} and a big step ${fmtMs(s.ownStep)}: ${raw(FORMULA.c)} = ${f3(s.c1)}. A round costs ${raw(FORMULA.cost)} = ${f3(K * s.c1 + 1)} big steps (the check costs about one, lesson 5.25).</p>`,
      `<p>Speed-up = ${raw(FORMULA.speedup)}, the paper's Theorem 3.8: ${s.words.toFixed(2)} / ${f3(K * s.c1 + 1)} = ${times(s.s)}. That is a floor estimate: real steps are slower than their floors, and the drafter's short steps likely more so (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: `Speed-up = ${FORMULA.short}: what a round gives, over what it costs in big steps.` },
    changes: [['+', `speed-up ${times(s.s)}`]], metrics: base,
    scene: () => barsCard('One round, in big steps', [
      { label: 'cost', v: K * s.c1 + 1, text: f3(K * s.c1 + 1), color: COL.own },
      { label: 'words', v: s.words, text: s.words.toFixed(2), color: COL.hit },
    ], `${times(s.s)} faster`),
  },
  {
    short: 'By α', chapter: 'concept', title: 'Speed-up against α, and the break-even',
    body: [
      `<p>Keep K = ${K} and c = ${f3(s.c1)} and vary α: ${s.table.map((x) => `${f2(x.a)} gives ${times(x.s)}`).join(', ')}. Each step of α adds more than the last: the gain grows faster than α does.</p>`,
      `<p>With K = ${K}, below α ≈ ${f2(s.breakEven)} a round costs more than it gives and speculation is slower than plain decoding; a smaller K may still pay. The paper shows that some number of guesses gains whenever ${raw(FORMULA.k1)} (its Corollary 3.9, where γ is its name for K). Its proof checks a single guess, where the gain is ${raw(FORMULA.k1gain)}. Here c = ${f3(s.c1)}.</p>`,
      `<p>So the drafter must be good enough to beat its own cost. A cheap drafter can afford a low α; an expensive one needs a high α.</p>`,
    ],
    callout: { kind: 'warn', text: `With K = ${K} and c = ${f3(s.c1)}, speculation loses time when α is below about ${f2(s.breakEven)}.` },
    changes: [['+', `break-even α ≈ ${f2(s.breakEven)}`]], metrics: base,
    scene: () => tableCard(`K = ${K}, c = ${f3(s.c1)}`, [['α', 14, 'start'], ['words', 260, 'end'], ['speed-up', 406, 'end']],
      s.table.filter((_, i) => i % 2 === 0).map((x) => [f2(x.a), x.words.toFixed(2), times(x.s)]), `break-even α ≈ ${f2(s.breakEven)}`),
  },
  {
    short: 'K', chapter: 'concept', title: 'How many guesses',
    body: [
      `<p>More guesses add words, but each adds less, while each costs c. For α = ${f2(ALPHA)} and c = ${f3(s.c1)}: ${s.ksweep.map((x) => `K = ${x.k} gives ${times(x.s)}`).join(', ')}. ${s.best.k === K ? `The best is K = ${K}, the setting we started with.` : `The best is K = ${s.best.k}, just ahead of K = ${K}.`}</p>`,
      `<p>The paper's advice: pick the K that maximises Theorem 3.8's speed-up, and since K is a whole number "${say('levNum')}". In our model, the best K falls when α falls or c rises (try it below).</p>`,
      `<p>It is a flat top: K from three to six are within a few per cent. The exact best is worth a benchmark, not more theory.</p>`,
    ],
    callout: { kind: 'tip', text: 'Try each K with your α and c and keep the best; near the top, the choice matters little.' },
    changes: [['~', `best K = ${s.best.k}`]], metrics: chips(s.bestWords.toFixed(2), f3(s.c1), times(s.best.s)),
    scene: () => barsCard(`Speed-up by K (α = ${f2(ALPHA)})`, s.ksweep.map((x) => ({ label: `K = ${x.k}`, v: x.s, text: times(x.s), color: x.k === s.best.k ? COL.hit : COL.own })), `best K = ${s.best.k}`),
  },
  {
    short: 'The log', chapter: 'concept', title: 'Reading vLLM\'s numbers',
    body: [
      `<p>vLLM's "Avg Draft acceptance rate" is accepted guesses over drafted guesses (${raw(say('acceptRateCode'))}). A guess after a rejection is never tested, yet counts as not accepted. So, under the model, it equals ${raw(FORMULA.shown)}, not α: for α = ${f2(ALPHA)} and K = ${K} it reads ${pct(s.shown)}. The example log of the first step is what our model gives for α = ${f2(ALPHA)}.</p>`,
      `<p>The number to use is the mean acceptance length (the bonus token is the one extra word the big model adds every round): "${say('meanLen')}" (${raw(say('meanLenCode'))}). It is the words per round from before, so solving that formula backwards gives the model's α: ${s.words.toFixed(2)} → α = ${f2(s.back)}. The log also prints a "${say('perPos').trim()}" for each place; under the model they fall like α, α², α³.</p>`,
      `<p>On /metrics the same come as counters: ${raw(METRICS.accepted)}, ${raw(METRICS.drafted)} and ${raw(METRICS.drafts)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'With two or more guesses per round, accepted ÷ drafted is below α. Use the mean acceptance length, which is words per round, and solve for α.' },
    changes: [['~', `${pct(s.shown)} in the log = α ${f2(s.back)}`]], metrics: base,
    scene: () => tableCard('Same server, three numbers', [['number', 14, 'start'], ['value', 406, 'end']], [
      ['acceptance rate (log)', pct(s.shown)],
      ['mean acceptance length', s.words.toFixed(2)],
      ['α (solved)', f2(s.back)],
    ], `${pct(s.shown)} is α = ${f2(s.back)}`, 2),
  },
  {
    short: 'Real α', chapter: 'concept', title: 'What α real drafters reach',
    body: [
      `<p>Leviathan et al. measured α for several pairs. A 6M-parameter drafter for a 97M model: ${f2(LEV.gptTemp.t0)} with greedy decoding and ${f2(LEV.gptTemp.t1)} with sampling. T5-small drafting for T5-XXL on English-to-German translation (EnDe): ${f2(LEV.rows[0].a)} greedy, ${f2(LEV.rows[3].a)} sampling. Even a bigram table (next word from the previous one only) reached ${f2(LEV.bigram)}. The paper's words: "${say('levTrivial')}"</p>`,
      `<p>The paper reports that for all its models, the sharper the adjusted distribution (more of the chance on one word, as at low temperature), the higher α. How much differs by pair: T5-small drops from ${f2(LEV.rows[0].a)} to ${f2(LEV.rows[3].a)} with sampling, while the 6M drafter stays at ${f2(LEV.gptTemp.t0)} and ${f2(LEV.gptTemp.t1)} (our reading of its Table 3). So measure α at the temperature you serve.</p>`,
      `<p>Our ${f2(ALPHA)} is an example in that range, not a measurement of Qwen3-0.6B.</p>`,
    ],
    callout: { kind: 'tip', text: 'Published α values run from near zero (a unigram table, which ignores the context) to about nine in ten; yours depend on the pair, the task and the temperature.' },
    changes: [['+', 'measured α: paper tables']], metrics: base,
    scene: () => tableCard('α measured (Leviathan et al.)', [['pair', 14, 'start'], ['α', 406, 'end']], [
      ['6M for 97M, greedy', f2(LEV.gptTemp.t0)],
      ['T5-small for XXL, greedy', f2(LEV.rows[0].a)],
      ['T5-small for XXL, sampling', f2(LEV.rows[3].a)],
      ['bigram for XXL, greedy', f2(LEV.bigram)],
    ], 'α depends on the pair'),
  },
  {
    short: 'Predicted', chapter: 'concept', title: 'Predicted against measured',
    body: [
      `<p>The paper compared Theorem 3.8 with its timings (t=0 is greedy, t=1 sampling). ${LEV.rows.map((x) => `${x.q} (α ${f2(x.a)}, c ${f2(x.c)}, K ${x.k}): predicted ${times(x.exp)}, measured ${times(x.emp)}`).join('; ')}. "${say('levMatch')}" "${say('levProfiler')}"</p>`,
      `<p>The paper names two causes for the gaps: differences between its implementation and the baseline, and its simplifying assumption that guesses pass independently with the same chance, which is "only an approximation".</p>`,
      `<p>And all of it was one request at a time: "${say('levBatch')}" A server rarely runs one request at a time. That is next.</p>`,
    ],
    callout: { kind: 'warn', text: 'The formula is a good first estimate, off by up to a third in the paper\'s own tests, and only for one request at a time.' },
    changes: [['~', 'model vs measurement']], metrics: base,
    scene: () => tableCard('Theorem 3.8 vs the clock', [['drafter (EnDe)', 14, 'start'], ['predicted', 300, 'end'], ['measured', 406, 'end']],
      LEV.rows.map((x) => [`${x.q}, t=${x.t}`, times(x.exp), times(x.emp)]), 'close, not exact'),
  },
  {
    short: 'Batch', chapter: 'concept', title: 'With many requests, the spare capacity runs out',
    body: [
      `<p>Speculation spends idle capacity: the paper's analysis needs this: "${say('levCompute')}". Now let B requests share a step, each with about ${fmtInt(CTX)} tokens of context (the chat of lesson 5.25, half-way through its answer). Two things grow. The drafter reads its own KV cache for every request, so its step is no longer cheap: c rises from ${f3(s.batch[0].c)} alone to ${f3(lastB.c)} at ${reqs(lastB.B)}. And the check carries ${raw(FORMULA.checkTokens)} tokens; in our floor it becomes compute-bound (the maths units, not memory, set its time) from ${reqs(s.mathsFrom)}.</p>`,
      `<p>In our floor, with α = ${f2(ALPHA)} and K = ${K}: ${s.batch.map((x) => `${reqs(x.B)} ${times(x.s)}`).join(', ')}. It turns slower than plain decoding from ${reqs(s.firstSlow)}. There the ${K} drafter steps cost ${f2(s.slowSplit.draft)} plain steps and the check ${f2(s.slowSplit.check)}: the drafter is most of the loss.</p>`,
      `<p>vLLM's docs say the same: "${say('dsdWhy')}" And they recommend speculation "${say('vIntro')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Speculation and batching use the same spare capacity. On a busy server there is little left, and speculation can slow every request.' },
    changes: [['-', `${times(s.batch[0].s)} → ${times(lastB.s)} at ${fmtInt(lastB.B)}`]], metrics: chips(s.words.toFixed(2), f3(lastB.c), times(lastB.s)),
    scene: () => barsCard(`Speed-up by batch size (K = ${K}, floor)`, s.batch.map((x) => ({ label: `${fmtInt(x.B)}`, v: x.s, text: times(x.s), color: x.s >= 1 ? COL.hit : COL.own })), `slower from ${fmtInt(s.firstSlow)} requests`),
  },
  {
    short: 'K by load', chapter: 'concept', title: 'Fewer guesses as the load grows',
    body: [
      `<p>The best K falls with the batch. In our floor, at the same ${fmtInt(CTX)}-token context: ${s.batch.map((x) => `${reqs(x.B)} K = ${x.best.k} (${times(x.best.s)})`).join(', ')}. With the right K, speculation still helps at every size here, just less.</p>`,
      `<p>vLLM ${VERSION} can do this for you. "${say('dsdWhat')}" You give ${raw(DSD_KEY)} in ${raw('--speculative-config')}, where "${say('dsdEntry')}" Its docs' example ends with: "${say('dsdKzero')}" The use case they name: "${say('dsdUse')}" Two limits: "${say('dsdTested')}"; and "${say('dsdDp')}" Their example is an EAGLE drafter for Llama, not our floor, so where K reaches zero there says little about our chat.</p>`,
      `<p>Our floor's numbers are a model; choose the ranges from benchmarks at each concurrency on your hardware.</p>`,
    ],
    callout: { kind: 'tip', text: 'Give vLLM a K for each range of batch sizes, down to zero where speculation stops paying.' },
    changes: [['~', `K ${s.batch[0].best.k} → ${lastB.best.k} as load grows`]], metrics: chips(s.lastBestWords.toFixed(2), f3(lastB.c), times(lastB.best.s)),
    scene: () => tableCard('Best K by batch size (floor)', [['requests', 14, 'start'], ['best K', 260, 'end'], ['speed-up', 406, 'end']],
      s.batch.filter((_, i) => i % 2 === 0).map((x) => [fmtInt(x.B), String(x.best.k), times(x.best.s)]), 'smaller K under load'),
  },
  {
    short: 'Long context', chapter: 'concept', title: 'Long contexts change the cost',
    body: [
      `<p>At ${fmtInt(LONG)} tokens of context, reading the KV cache, not the weights, takes a growing share of each step. Our drafter has a full KV cache of its own, so its cost grows too: in our floor, c is ${f3(s.longBatch[0].c)} for one request and ${f3(s.longBatch[s.longBatch.length - 1].c)} at ${reqs(s.longBatch[s.longBatch.length - 1].B)}, the most requests that fit in this GPU's memory next to the drafter. With K = ${K}, speculation is slower from ${reqs(s.longSlow)}; at ${reqs(s.longBatch[s.longBatch.length - 1].B)} the best K (${s.longBatch[s.longBatch.length - 1].best.k}) gives ${times(s.longBatch[s.longBatch.length - 1].best.s)}.</p>`,
      `<p>MagicDec turns this around. It notes that "${say('mdWisdom')}" Its fix: "${say('mdSparse')}" Its result: "${say('mdResult')}" Its drafter, models and hardware differ from our floor's.</p>`,
      `<p>So a drafter's cost is not fixed by its size: at long contexts, what it reads per request matters as much (our reading of the floor and MagicDec).</p>`,
    ],
    callout: { kind: 'insight', text: 'At long contexts the drafter\'s own KV cache can make it expensive; drafters that read less of it keep speculation paying.' },
    changes: [['~', `c at ${fmtInt(LONG)} tokens: ${f2(s.longBatch[0].c)}`]], metrics: chips(s.words.toFixed(2), f3(s.longBatch[0].c), times(s.longBatch[0].s)),
    scene: () => barsCard(`${fmtInt(LONG)}-token context (K = ${K}, floor)`, s.longBatch.map((x) => ({ label: `${fmtInt(x.B)}`, v: x.s, text: times(x.s), color: x.s >= 1 ? COL.hit : COL.own })), 'the drafter\'s cache costs too'),
  },
  {
    short: 'Decide', chapter: 'result', title: 'Keep it, tune it, or switch it off',
    body: [
      `<p>For the chat of the first step: the log's ${pct(s.shown)} means α ≈ ${f2(s.back)}, so one request at a time gains about ${times(s.s)} by our floor${s.best.k === K ? '' : `, with K = ${s.best.k} slightly better`}. Keep it, and lower K as the batch grows; switch it off only where even a single guess per round loses.</p>`,
      `<p>The method in general: read the mean acceptance length and solve for α; time a drafter step, a plain step and a check step at your batch size; compute the speed-up (${raw(FORMULA.speedup)} while the check costs one plain step); check it against a benchmark at your real concurrency. Where the mean acceptance length is below one plus K·c, lower K first.</p>`,
      `<p>Published comparisons need the same care. A controlled study of drafters found that "${say('baShrink')}" and that "${say('baCond')}" Next: drafters that need no second model (lesson 5.27).</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure α from the mean acceptance length, c at your batch size, and benchmark at your real concurrency before you trust a speed-up.' },
    changes: [['+', `keep: ${times(s.s)} alone, smaller K under load`]], metrics: base,
    scene: () => textCard('The decision', [
      'mean acceptance length → α',
      'c at your batch size',
      `speed-up = ${FORMULA.short}`,
      'below one: lower K, or switch off',
    ], 'measure, then decide'),
  },
];

// ---------- Try it ---------------------------------------------------------------

function tryIt(el) {
  el.innerHTML = `<h2>Try it: does speculation pay here?</h2>
    <p class="lead">Qwen3-8B with the Qwen3-0.6B drafter on one H100, by lesson 5.12's floor. Choose α, the number of guesses, the number of requests in a step and the context length.</p>
    <div class="try-grid">
      <div class="controls">
        <label for="y-a">α (one guess passes)</label>
        <select id="y-a">${TRY.alphas.map((a) => `<option value="${a}"${a === ALPHA ? ' selected' : ''}>${f2(a)}</option>`).join('')}</select>
        <label for="y-k">Guesses per round (K)</label>
        <select id="y-k">${TRY.ks.map((k) => `<option value="${k}"${k === K ? ' selected' : ''}>${k}</option>`).join('')}</select>
        <label for="y-b">Requests in a step</label>
        <select id="y-b">${TRY.batches.map((b) => `<option value="${b}">${fmtInt(b)}</option>`).join('')}</select>
        <label for="y-c">Context per request</label>
        <select id="y-c">${TRY.ctxs.map((c) => `<option value="${c}">${fmtInt(c)} tokens</option>`).join('')}</select>
        <div class="out" id="y-out" aria-live="polite"></div>
        <div class="note" id="y-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="y-svg" class="stage" role="img" aria-label="Speed-up for each number of guesses at these settings"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const st = tryState({ a: +$('y-a').value, k: +$('y-k').value, B: +$('y-b').value, ctx: +$('y-c').value });
    const rows = [['Words per round', st.words.toFixed(2)], ['c', f2(st.c)], ['Speed-up', times(st.s)], ['Log would show', st.k ? pct(st.shown) : '—']];
    $('y-out').innerHTML = rows.map(([kk, v]) => `<div class="metric set"><div class="k">${kk}</div><div class="v">${v}</div></div>`).join('');
    $('y-note').textContent = tryNote(st);
    const bars = TRY.ks.filter((k) => k > 0).map((k) => { const x = tryState({ a: st.a, k, B: st.B, ctx: st.ctx }); return { label: `K = ${k}`, v: x.s, text: times(x.s), color: k === st.k ? COL.hit : x.s >= 1 ? COL.mixed : COL.own }; });
    paint($('y-svg'), () => barsCard('Speed-up by K at these settings', bars, `${times(st.s)} at K = ${st.k}`));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'specpays', number: '5.26', track: 'Track 5: Inference engineering', section: 'E. Shortcuts and controls',
  title: 'When speculation pays',
  summary: `How α, the number of guesses and the cost of the drafter set the speed-up, what vLLM ${VERSION}'s acceptance numbers mean, and why a busy server can be slowed by speculation.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.27 Drafting I: n-gram and Medusa', nextHref: '#/5.27/1',
  metrics: [{ key: 'words', label: 'Words' }, { key: 'c', label: 'c' }, { key: 's', label: 'Speed-up' }],
  legend: [],
  goals: [
    { text: 'Words per round and the speed-up formula', step: 3 },
    { text: 'Break-even and the best number of guesses', step: 5 },
    { text: 'Reading vLLM\'s acceptance numbers', step: 7 },
    { text: 'Batch load, long contexts, and when to switch off', step: 10 },
  ],
  steps,
  extras: {
    tryit: tryIt,
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./spec_pays.py', import.meta.url), 'The formulas of this lesson in a few lines: words per round, the speed-up, the break-even α, the best K, α from vLLM\'s mean acceptance length, and a simulation of rounds. Change α, K or c and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/specpays/math.js'),
  },
};
