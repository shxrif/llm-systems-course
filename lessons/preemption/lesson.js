// Lesson 5.13: When memory runs out. Every number comes from ./math.js (and 5.7-5.12 through it);
// no number is typed here (tests/check-preemption.mjs fails if one is).
import {
  story, quiz, PCIE, HF, PAPER, VLLM, QUOTES, MODELS, GPUS, KV_DTYPES, SOURCES, CHECKED,
  firstShortfall, stepsBought, bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtTokens,
} from './math.js';
import { stepFloor } from '../chunking/math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const sf = s.sf, T = (n) => fmtTokens(n);
const ms = (x) => `${(x * 1e3).toFixed(1)} ms`;
const metric = (v, tone, sub) => ({ v, tone, sub });
const rounds = Array.from({ length: s.roundsServed }, (_, i) => ({ step: i * s.B + 1, left: s.free - (i + 1) * s.R }));

// ---------- scenes ----------------------------------------------------------

function textCard(title, lines, hero, { note, W = 420 } = {}) {
  const H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach(([txt, bold, cls], i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, weight: bold ? 700 : 400, cls: cls || '' }); });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
  if (note) out += pill(450, 280 + (H * k) / 2 + 30, note, {});
  return asCard({ kind: 'text', title, lines, hero, note }, out);
}

const shortfallCard = () => textCard(`${s.R} chats of ${T(s.L)}, ${s.free} free blocks`, [
  ...rounds.map((r) => [`step ${r.step}: ${s.R} new blocks, ${r.left} left`]),
  [`step ${sf.step}: ${sf.need} needed, ${sf.left} left`, true],
  [`each chat needs a new block every ${s.B} tokens`, false, 'muted'],
], `step ${sf.step}: ${sf.short} blocks short`);

const victimCard = () => textCard('Pause the latest arrival', [
  ['running chats, in arrival order'],
  [`chat ${s.R}, the last to arrive, is paused`, true],
  [`all ${s.victimBlocks} of its blocks go back to the pool`],
  [`free: ${sf.left} + ${s.victimBlocks} = ${s.freeAfter} blocks`],
], `chat ${s.R} pauses; ${s.victimBlocks} blocks free`, { note: `the other ${s.R - 1} run ${s.bought} more steps` });

const waysCard = () => textCard(`Bringing back ${T(s.victimTokens)}`, [
  ['swap', true], [`copy ${fmtGB(s.kvBytes)} to CPU memory and back`], [`at least ${ms(s.swapRoundS)} over ${PCIE.label}`],
  ['recompute', true], [`read all ${fmtInt(s.victimTokens)} tokens as one prompt`], [`at least ${ms(s.recomputeS)} of GPU math`],
], 'two ways back');

const paperCard = () => textCard('PagedAttention paper, measured', [
  ['small blocks: recomputing wins', false], [`blocks of ${PAPER.comparableFrom} to ${PAPER.comparableTo} tokens: about the same`, true], ['large blocks: swapping wins', false],
  [`a block in vLLM ${VLLM.version}: ${s.copiesPerBlock} pieces of ${fmtInt(s.smallCopyBytes)} bytes`, false, 'muted'],
], `about the same at ${PAPER.comparableFrom}–${PAPER.comparableTo} tokens`);

const enginesCard = () => textCard('Engines today', [
  [`vLLM ${VLLM.version}`, true], ['recompute from scratch; CPU offloading', false], ['only if you give it a buffer (off by default)', false],
  ['Hugging Face Transformers', true], ['offload the newest: to a CPU pool if set,', false], ['else re-queue it (recompute)', false],
], 'recompute first, offload if you add room');

const fewerCard = () => textCard('Fewer pauses (vLLM docs)', [
  ['give the KV cache more memory', false], ['lower max_num_seqs or the token budget', false], ['spread the model over more GPUs', false],
  ['hold back new prompts when nearly full', false, 'muted'], [`(Hugging Face keeps ${HF.safetyPct}% free)`, false, 'muted'],
], 'more room, or fewer chats at once');

// ---------- steps -----------------------------------------------------------

const base = { free: metric(`${s.free}`, '', 'free blocks'), short: metric(`step ${sf.step}`, 'bad', `${sf.short} blocks short`) };
const paused = { ...base, freed: metric(fmtInt(s.victimBlocks), 'good', `+${s.bought} steps`) };
const costs = { ...paused, back: metric(ms(s.recomputeS), '', 'recompute, at least') };

const steps = [
  {
    short: 'Runs out', chapter: 'problem',
    title: 'The pool runs out mid-answer',
    body: [
      `<p>Back to lesson 5.11's server: ${s.R} chats of ${T(s.L)} hold ${fmtInt(s.p.pool - s.free)} of the pool's ${fmtInt(s.p.pool)} blocks, leaving ${s.free}. Nobody is admitted, but the chats keep writing, and each needs a new block every ${s.B} tokens.</p>`,
      `<p>They take ${s.R} blocks at step ${rounds[0].step} and ${s.R} more at step ${rounds[rounds.length - 1].step}. At step ${sf.step} they need ${sf.need} again, and only ${sf.left} are left: <b>${sf.short} chats can't write their next token</b>.</p>`,
      `<p>The pool was nearly full when the chats started, and nobody knew how long the answers would be (lesson 5.8). This is the normal case for a busy server, not a bug.</p>`,
    ],
    callout: { kind: 'warn', text: `vLLM's docs: there are times when KV cache space is insufficient to handle all batched requests.` },
    changes: [['+', `${s.R} chats growing`], ['~', `step ${sf.step}: ${sf.short} blocks short`]],
    metrics: base,
    scene: shortfallCard,
  },
  {
    short: 'Pause one', chapter: 'technique',
    title: 'Pause one request',
    body: [
      `<p>The server must free memory now, so it <b>preempts</b> a running request: pauses it and takes back its blocks. Which one? Serving first-come-first-served (FCFS), the PagedAttention paper pauses the one that arrived last, so the earliest requests always finish first and nobody starves.</p>`,
      `<p>vLLM ${VLLM.version} pauses the request at the end of its running list (with priorities, the lowest priority). That is usually the newest, here chat ${s.R}; a request that was paused and resumed rejoins at the end. It repeats until the blocks fit, and may pause the requester itself. The paused request goes to the front of the waiting queue.</p>`,
      `<p>It frees <b>all</b> of its blocks, not just one: a chat missing some of its K and V can't run a step anyway.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: "${QUOTES.latestFirst}"; and "${QUOTES.allOrNothing}".` },
    changes: [['~', `chat ${s.R} paused: ${s.victimBlocks} blocks freed`]],
    metrics: paused,
    scene: victimCard,
  },
  {
    short: 'Buys time', chapter: 'insight',
    title: 'One pause buys many steps',
    body: [
      `<p>Chat ${s.R} held ${T(s.victimTokens)}: ${s.victimBlocks} blocks. With them back, ${s.freeAfter} blocks are free, and the other ${s.R - 1} chats need only ${s.R - 1} every ${s.B} steps.</p>`,
      `<p>So they run <b>${s.bought} more steps</b>, counting step ${sf.step}, before the pool is short again. Each pause is rare, but it is not free: the paused chat has lost its whole cache.</p>`,
      `<p>Its user sees no new tokens until it comes back. How it comes back is the real choice.</p>`,
    ],
    callout: { kind: 'tip', text: `A paused request goes back to the waiting queue; it returns when blocks are free again (lesson 5.11's admission check).` },
    changes: [['+', `${s.freeAfter} blocks free; ${s.bought} more steps`]],
    metrics: paused,
    scene: victimCard,
  },
  {
    short: 'Two ways', chapter: 'technique',
    title: 'Two ways back',
    body: [
      `<p><b>Swapping</b> copies the paused request's blocks to CPU memory, then copies them back when there is room, like an operating system paging to disk.</p>`,
      `<p><b>Recomputing</b> throws the cache away and rebuilds it: the prompt and the answer so far go through the model again, as one long prompt.</p>`,
      `<p>Recomputing is cheaper than writing the answer the first time: tokens that took one step each are read together, like any prompt. In vLLM the paused request restarts with zero tokens processed and is scheduled like a new one: the token budget may cut it into pieces (lesson 5.12), and blocks still cached can save part of it (more below).</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: "${QUOTES.onePass}".` },
    changes: [['+', 'swap: copy out and back'], ['+', 'recompute: one prefill']],
    metrics: costs,
    scene: waysCard,
  },
  {
    short: 'Which', chapter: 'tradeoff',
    title: 'Which way costs less',
    body: [
      `<p>Chat ${s.R}'s K and V are ${fmtGB(s.kvBytes)}. Recomputing ${fmtInt(s.victimTokens)} tokens means about ${s.fwd} × ${fmtInt(s.victimTokens)} × ${(s.layerParams / 1e9).toFixed(2)} billion operations (lesson 5.12's floor). ${PCIE.label}, the link between the GPU and CPU memory, moves ${PCIE.perDirectionGBs} GB/s each way (NVIDIA's ${PCIE.GBs} GB/s counts both directions), so swapping needs at least ${ms(s.swapOneWayS)} each way, <b>${ms(s.swapRoundS)}</b> in all. At ${s.tflops} trillion per second that is at least <b>${ms(s.recomputeS)}</b> of GPU math, time taken from everyone's steps.</p>`,
      `<p>On paper swapping wins, but those copies are small: in vLLM ${VLLM.version} one block is ${s.copiesPerBlock} separate pieces of ${fmtInt(s.smallCopyBytes)} bytes, one per layer with K and V side by side, and many small copies don't reach full speed. Swapping also needs CPU memory set aside.</p>`,
      `<p>The paper measured both: with blocks of ${PAPER.comparableFrom} to ${PAPER.comparableTo} tokens they performed about the same end to end.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: "${QUOTES.smallBlocks}". "${QUOTES.comparable}"` },
    changes: [['~', `swap ≥ ${ms(s.swapRoundS)}; recompute ≥ ${ms(s.recomputeS)}`]],
    metrics: costs,
    scene: paperCard,
  },
  {
    short: 'Today', chapter: 'case',
    title: 'Case: what engines do now',
    body: [
      `<p>vLLM ${VLLM.version} recomputes: a preempted request goes back to the queue with its count of processed tokens set to zero. It can also offload KV blocks to a CPU buffer, a second, slower place to keep them (<code>kv_offloading_size</code>, off by default); its docs don't tie this to preemption.</p>`,
      `<p>Hugging Face Transformers calls its pause <b>offloading</b>: it pauses the newest active requests, as few as needed. If a CPU pool is set and has room, their cache is copied there; otherwise the request is reset and re-queued, which means recomputing.</p>`,
      `<p>With prefix caching on (lesson 5.23), freed blocks keep their contents until the pool reuses them, so a paused request that comes back soon may find part of its prompt still cached, and recompute less.</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's docs: "${QUOTES.docsRecompute}" Hugging Face's docs: "${QUOTES.hfNewest}"` },
    changes: [['+', `vLLM: recompute; CPU offloading optional`]],
    metrics: costs,
    scene: enginesCard,
  },
  {
    short: 'Too often', chapter: 'tradeoff',
    title: 'When pausing happens too often',
    body: [
      `<p>Each pause costs the paused user time, and recomputing takes GPU time from everyone else. If pauses keep coming, the server spends its steps rebuilding caches instead of writing answers: from outside the GPU looks busy, yet fewer answers finish. vLLM prints a warning when it preempts.</p>`,
      `<p>vLLM's docs list the fixes: give the KV cache more memory, run fewer requests at once (a lower request cap or token budget), or spread the model over more GPUs so each has more room.</p>`,
      `<p>Hugging Face's default FIFO (first in, first out) scheduler also keeps a margin: below ${HF.safetyPct}% free cache it stops admitting new prompts, so running chats have room to grow. Lesson 5.22 returns to these knobs.</p>`,
    ],
    callout: { kind: 'warn', text: `vLLM's docs: "${QUOTES.docsLatency}".` },
    changes: [['+', 'fix: more memory, or fewer chats at once']],
    metrics: costs,
    scene: fewerCard,
  },
  {
    short: 'Recap', chapter: 'recap',
    title: 'Recap',
    body: [
      `<ul class="takeaways">
        <li>Answers grow every step, so a full pool runs short mid-answer: here at step ${sf.step}, ${sf.short} blocks short.</li>
        <li>The server pauses the latest arrival and frees all its blocks: ${s.victimBlocks} blocks, ${s.bought} more steps for the rest.</li>
        <li>It comes back by swapping (at least ${ms(s.swapRoundS)} of copies, many of them small) or by recomputing in one prefill (at least ${ms(s.recomputeS)}); the paper found them about the same at ${PAPER.comparableFrom}–${PAPER.comparableTo}-token blocks.</li>
        <li>vLLM recomputes by default, with CPU offloading as an optional tier; frequent pauses mean too little memory for the load.</li>
      </ul>`,
    ],
    callout: { kind: 'next', text: `Next: 5.14 Who goes next?, how scheduling policies decide who waits.` },
    changes: [],
    metrics: costs,
    scene: waysCard,
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  const m = MODELS['qwen3-8b'], gpu = GPUS['h100-sxm'];
  const perTok = bytesPerToken(m, KV_DTYPES.bf16.bytes), pool = poolBlocks(kvBudget(gpu.bytes, m.weightBytes), perTok, s.B);
  el.innerHTML = `
    <h2>Try it: fill the pool</h2>
    <p class="lead">${m.name} on one ${gpu.name}: chats keep growing until the pool runs short. Floors at peak speeds.</p>
    <div class="calc">
      <div>
        <label for="p-run">Chats: <span class="val" id="p-run-v"></span></label>
        <input type="range" id="p-run" min="1" max="${s.R * 2}" step="1" value="${s.R}" />
        <label for="p-len">Tokens each: <span class="val" id="p-len-v"></span></label>
        <input type="range" id="p-len" min="${s.B}" max="${m.maxContext}" step="${s.B}" value="${s.L}" />
        <div class="out" id="p-out" aria-live="polite"></div>
        <div class="note" id="p-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="p-svg" class="stage" role="img" aria-label="Pool use"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const R = +$('p-run').value, L = +$('p-len').value;
    $('p-run-v').textContent = fmtInt(R); $('p-len-v').textContent = fmtTokens(L);
    const used = R * blocksFor(L, s.B), free = pool - used, note = $('p-note');
    if (free < 0) { $('p-out').innerHTML = ''; note.className = 'note bad'; note.textContent = `These chats need ${fmtInt(used)} blocks; the pool holds ${fmtInt(pool)}. They can't all be running.`; paint($('p-svg'), () => ''); return; }
    const f = firstShortfall(R, L, free, s.B, m.maxContext);
    if (f.step == null || R === 1) { $('p-out').innerHTML = ''; note.className = 'note'; note.textContent = f.step == null ? `The chats reach ${m.name}'s limit of ${fmtTokens(m.maxContext)} before the pool runs short: no pause needed.` : 'With one chat there is nobody to pause it for: it pauses itself and waits.'; paint($('p-svg'), () => ''); return; }
    const vt = L + f.step - 1, vb = blocksFor(vt, s.B);
    const kv = vt * perTok, rec = stepFloor({ tokens: vt, kvReadBytes: 0, kvWriteBytes: kv }, m, gpu).s;
    const after = f.left + vb - (R - 1) * (blocksFor(vt + 1, s.B) - blocksFor(vt, s.B));
    const more = R > 1 ? stepsBought(R, vt + 1, after, s.B) + 1 : '—';
    $('p-out').innerHTML = [
      ['Free blocks now', fmtInt(free)], ['First short at step', fmtInt(f.step)], ['Paused chat frees', `${fmtInt(vb)} blocks`],
      ['Recompute it, at least', ms(rec)], [`Swap it out and back, at least`, ms((2 * kv) / (PCIE.perDirectionGBs * 1e9))], ['Steps bought', typeof more === 'number' ? fmtInt(more) : more],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    note.className = 'note'; note.textContent = `${fmtInt(R)} chats need ${fmtInt(R)} new blocks every ${s.B} tokens; ${fmtInt(free)} free blocks last until step ${fmtInt(f.step)}.`;
    paint($('p-svg'), () => textCard('This pool', [[`${fmtInt(used)} of ${fmtInt(pool)} blocks held`], [`short at step ${fmtInt(f.step)}`, true]], `pause at step ${fmtInt(f.step)}`));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'preemption',
  number: '5.13',
  track: 'Track 5: Inference engineering',
  section: 'C. Batching and scheduling',
  title: 'When memory runs out',
  summary: 'Whom a server pauses when growing answers fill the KV cache, and why it usually recomputes instead of copying the cache out.',
  minutes: 10, // reading time: my estimate, the one number not computed
  level: 'Intermediate',
  nextLesson: '5.14 Who goes next?',
  nextHref: '#/5.14/1',
  metrics: [
    { key: 'free', label: 'Free blocks' },
    { key: 'short', label: 'Pool short at' },
    { key: 'freed', label: 'Pause frees' },
    { key: 'back', label: 'Way back' },
  ],
  legend: [],
  goals: [
    { text: 'Why a full pool runs short mid-answer', step: 1 },
    { text: 'Whom the server pauses, and why all its blocks', step: 2 },
    { text: 'Swapping vs recomputing, and what each costs', step: 4 },
    { text: 'What vLLM and Hugging Face do, and how to pause less', step: 6 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_preemption.py', import.meta.url), 'When the pool runs short, what one pause frees, and what each way back costs. Change the chats and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/preemption/math.js'),
  },
};
