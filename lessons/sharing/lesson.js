// Lesson 5.9: Sharing without copying. Every number comes from ./math.js (and 5.7 / 5.8 through it);
// no number is typed here (tests/check-sharing.mjs fails if one is).
import {
  story, quiz, PAPER, QUOTES, VLLM, TOY, STORY, MODELS, GPUS, KV_DTYPES, SOURCES, CHECKED, BLOCK_CHOICES,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, blocksAlone, blocksShared, savedPct, copiesMade,
  fmtInt, fmtGB, fmtBytes, fmtTokens,
} from './math.js';
import { makeIso, box, pill, pillStep, text, wire, labelScaleNow } from '../../js/iso.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const q = s.q, ex = s.ex;
const ANSWER = { A: 'var(--c-a)', B: 'var(--c-b)', C: 'var(--c-c)', D: 'var(--c-d)' };
const NAMES = Object.keys(ANSWER).slice(0, ex.answers);
const T = (n) => fmtTokens(n);
const pct = (x) => `${x.toFixed(1)}%`;
const metric = (v, tone, sub) => ({ v, tone, sub });

// ---------- scenes ----------------------------------------------------------

// Each answer stored on its own: the same long prompt, again and again, then a short answer.
function repeatedPrompts() {
  const iso = makeIso({ scale: 22, ox: 300, oy: 110 });
  const L = 10, La = (L * ex.answerTokens) / ex.prompt, D = 1.3, H = 0.9;
  let out = '';
  NAMES.forEach((a, k) => {
    const y = k * 2.4;
    out += box(iso, { x: 0, y, z: 0, w: L, d: D, h: H, color: 'var(--c-kv)', cls: 'thin pop', delay: 0.05 * k });
    out += box(iso, { x: L, y, z: 0, w: Math.max(La, 0.3), d: D, h: H, color: ANSWER[a], cls: 'thin pop', delay: 0.05 * k + 0.1 });
    const e = iso.p(L + Math.max(La, 0.3), y + D / 2, H / 2);
    out += pill(e[0] + 14, e[1], `answer ${a}`, { anchor: 'start', swatch: ANSWER[a], minor: true });
  });
  const mid = iso.p(L / 2, 0, H);
  out += pill(mid[0] + 40, mid[1] - 40, `the same ${T(ex.prompt)}, ${ex.answers} times`, { hero: true });
  const low = iso.p(L / 2, (ex.answers - 1) * 2.4 + D, 0);
  out += pill(low[0] - 30, low[1] + 34, `each answer: ${T(ex.answerTokens)}`, {});
  return out;
}

// The toy pool (blocks of 4 tokens). Prompt blocks are teal; each answer's own blocks take its colour.
// A block's height shows how full it is. Blocks shared by more than one answer carry a "ref" label.
const GRID = { cols: 4, S: 1.5, G: 0.4, H: 1.3 };
const cellXY = (b) => [(b % GRID.cols) * (GRID.S + GRID.G), Math.floor(b / GRID.cols) * (GRID.S + GRID.G)];

function cowScene(snap, { hero, arrows = false } = {}) {
  const iso = makeIso({ scale: 28, ox: 640, oy: 190 });
  const { cols, S, H } = GRID, rows = Math.ceil(TOY.poolBlocks / cols), step = GRID.S + GRID.G;
  const owner = {}; // which answer owns a block alone (shared prompt blocks have none)
  for (const a of TOY.answers) for (const b of snap.answers[a].table) if (snap.ref[b] === 1) owner[b] = a;
  let out = box(iso, { x: -0.5, y: -0.5, z: -0.3, w: cols * step + 0.6, d: rows * step + 0.6, h: 0.3, color: 'var(--c-plate)', shadow: 0.6 });
  const order = [...Array(TOY.poolBlocks).keys()].sort((a, b) => { const [ax, ay] = cellXY(a), [bx, by] = cellXY(b); return ax + ay - (bx + by); });
  const refPills = [];
  for (const b of order) {
    const [x, y] = cellXY(b), r = snap.ref[b] || 0;
    let h = H * 0.25;
    if (!r) out += box(iso, { x, y, z: 0, w: S, d: S, h, color: 'var(--c-free)', cls: 'thin' });
    else {
      const f = snap.fill[b] / TOY.blockTokens, color = r > 1 ? 'var(--c-kv)' : ANSWER[owner[b]];
      h = H;
      out += box(iso, { x, y, z: 0, w: S, d: S, h: H * f, color, cls: 'thin pop', delay: 0.02 * b });
      if (f < 1) out += box(iso, { x, y, z: H * f, w: S, d: S, h: H * (1 - f), cls: 'reserved' });
      if (r > 1) refPills.push([b, r]);
    }
    const top = iso.p(x + S / 2, y + S / 2, h);
    out += text(top[0], top[1] + 5, String(b), { anchor: 'middle', size: 14, weight: 700, cls: 'num' });
  }
  if (arrows) for (const [from, to] of snap.copies) {
    const [fx, fy] = cellXY(from), [tx, ty] = cellXY(to);
    out += wire(iso, [[fx + S / 2, fy + S / 2, H + 0.3], [fx + S / 2, fy + S / 2, H + 1.1], [tx + S / 2, ty + S / 2, H + 1.1], [tx + S / 2, ty + S / 2, H + 0.3]], { arrow: true });
  }
  // one label per reference count, e.g. "blocks 0, 1: ref 3"
  const groups = {};
  for (const [b, r] of refPills) (groups[r] = groups[r] || []).push(b);
  Object.entries(groups).forEach(([r, bs], k) => {
    const word = bs.length > 1 ? 'blocks' : 'block';
    const at = iso.p(0, 0, H); // just above the pool's back corner, under the main label
    out += pill(at[0] + 100, at[1] - pillStep() - k * pillStep(), `${word} ${bs.join(', ')}: ref ${r}`, { anchor: 'start', tone: 'accent' });
  });
  const back = iso.p(0, 0, H);
  out += pill(back[0] - 40, back[1] - (Object.keys(groups).length + 1) * pillStep() - 8, hero, { hero: true });
  const front = iso.p(cols * step, rows * step, 0);
  out += pill(front[0], front[1] + 30, `toy pool: ${TOY.poolBlocks} blocks of ${TOY.blockTokens} tokens`, { minor: true });
  out += tableCard(snap, 16, iso.p(0, rows * step, 0)[1] - 40);
  return out;
}

function tableCard(snap, x0, yMid) {
  const rowH = 30, W = 190, H = 40 + TOY.answers.length * rowH;
  let inner = t2(12, 24, 'Block tables', { size: 14, weight: 700 });
  TOY.answers.forEach((a, k) => {
    const y = 36 + k * rowH;
    inner += `<rect class="bar" x="12" y="${y + 4}" width="14" height="14" rx="3" fill="${ANSWER[a]}"/>` + t2(32, y + 16, a, { size: 14, weight: 700 });
    snap.answers[a].table.forEach((b, j) => {
      const bx = 52 + j * 32, shared = snap.ref[b] > 1;
      inner += `<rect class="cell${shared ? ' shared' : ''}" x="${bx}" y="${y}" width="28" height="22" rx="4"/>` + t2(bx + 14, y + 16, String(b), { size: 14, weight: 600, anchor: 'middle' });
    });
  });
  const k = labelScaleNow();
  return card(x0, yMid - (H * k) / 2, W, H, inner);
}

// Two bars: blocks for the example request, stored apart or shared.
function countCard() {
  const W = 440, H = 120, L = W - 240, mx = s.alone;
  let inner = t2(12, 24, `${ex.answers} answers, prompt of ${T(ex.prompt)}`, { size: 14, weight: 700 });
  [['apart', s.alone, s.aloneBytes, 'var(--c-wait)'], ['shared', s.shared, s.sharedBytes, 'var(--c-kv)']].forEach(([lab, n, bytes, col], k) => {
    const y = 44 + k * 34;
    inner += t2(12, y + 16, lab, { size: 14 });
    inner += `<rect class="bar" x="84" y="${y}" width="${Math.max(2, (L * n) / mx).toFixed(1)}" height="22" rx="4" fill="${col}"/>`;
    inner += t2(92 + (L * n) / mx, y + 16, `${fmtInt(n)} (${fmtGB(bytes)})`, { size: 14, weight: 700 });
  });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 150 - (H * k) / 2, W, H, inner);
  const below = 150 + (H * k) / 2;
  out += pill(450, below + 40, `${pct(s.saved)} of the blocks saved`, { hero: true });
  out += pill(450, below + 40 + pillStep() + 16, `requests that fit: ${s.fitAlone} → ${s.fitShared}`, {});
  return out;
}

// The paper's measured savings as ranges, with this lesson's two examples marked.
function paperRanges() {
  const W = 470, L = W - 200, rows = [
    ['parallel, Alpaca', PAPER.parallelAlpaca], ['parallel, ShareGPT', PAPER.parallelShareGpt],
    ['beam, Alpaca', PAPER.beamAlpaca], ['beam, ShareGPT', PAPER.beamShareGpt],
  ];
  const H = 44 + rows.length * 30 + 70;
  let inner = t2(12, 24, 'Blocks saved by sharing (OPT-13B)', { size: 14, weight: 700 });
  rows.forEach(([lab, [lo, hi]], k) => {
    const y = 40 + k * 30;
    inner += t2(12, y + 15, lab, { size: 14 });
    inner += `<rect class="track" x="190" y="${y + 3}" width="${L}" height="14" rx="4"/>`;
    inner += `<rect class="bar" x="${(190 + (L * lo) / 100).toFixed(1)}" y="${y + 3}" width="${((L * (hi - lo)) / 100).toFixed(1)}" height="14" rx="3" fill="var(--c-kv)"/>`;
    inner += t2(194 + (L * hi) / 100, y + 15, `${lo}–${hi}%`, { size: 14, weight: 700 });
  });
  const yy = 44 + rows.length * 30;
  inner += t2(12, yy + 16, `our long prompt: ${pct(s.saved)}`, { size: 14, weight: 700 });
  inner += t2(12, yy + 40, `our short prompt: ${pct(s.shortSaved)}`, { size: 14 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 200 - (H * k) / 2, W, H, inner);
  out += pill(450, 200 - (H * k) / 2 - 36, 'long prompts save more', { hero: true });
  return out;
}

function todayCard() {
  const W = 360, H = 112;
  let inner = t2(12, 26, `vLLM ${VLLM.version} today`, { size: 14, weight: 700 });
  inner += t2(12, 54, `a request with n answers runs as`, { size: 14 });
  inner += t2(12, 74, `n child requests`, { size: 14, weight: 700 });
  inner += t2(12, 100, `prefix caching shares full blocks only`, { size: 13, cls: 'muted' });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 170 - (H * k) / 2, W, H, inner);
  out += pill(450, 170 - (H * k) / 2 - 36, 'n answers, n child requests', { hero: true });
  return out;
}

// ---------- steps -----------------------------------------------------------

const sh = s.snap.shared, cp = s.snap.copy, en = s.snap.end;
const [first, second] = cp.copies; // [from, to] pairs
const lastA = TOY.answers[TOY.answers.length - 1];
const promptBlocksToy = sh.promptBlocks, tailBlock = promptBlocksToy[promptBlocksToy.length - 1];
const fullToy = promptBlocksToy.slice(0, -1);
const tailFill = sh.fill[tailBlock];

const base = { answers: metric(`${ex.answers}`, '', `prompt: ${T(ex.prompt)}`), alone: metric(fmtInt(s.alone), 'bad', fmtGB(s.aloneBytes)) };
const withShared = { ...base, shared: metric(fmtInt(s.shared), 'good', fmtGB(s.sharedBytes)), saved: metric(pct(s.saved), 'good') };
const withFit = { ...withShared, fit: metric(`${s.fitShared}`, 'good', `was ${s.fitAlone}`) };

const steps = [
  {
    short: 'Four drafts', chapter: 'problem',
    title: 'Several answers, the same prompt',
    body: [
      `<p>Back to the support bot from lesson 5.7. It now writes <b>${ex.answers} answers</b> to one question and keeps the best one. Each answer differs because every next token is picked at random. One request asking for several answers is called <b>parallel sampling</b>.</p>`,
      `<p>The question comes with a pasted document, so the prompt is <b>${T(ex.prompt)}</b> long. Each answer adds ${T(ex.answerTokens)}.</p>`,
      `<p>Stored apart, each answer keeps its own copy of the whole prompt: ${ex.answers} × ${fmtInt(s.perAnswerAlone)} = <b>${fmtInt(s.alone)} blocks</b> of ${s.B} tokens, ${fmtGB(s.aloneBytes)} for ${q.name}.</p>`,
    ],
    callout: { kind: 'warn', text: `Most of that memory holds the same prompt, ${ex.answers} times over.` },
    changes: [['+', `${ex.answers} answers to one prompt`], ['~', `${fmtInt(s.alone)} blocks, stored apart`]],
    metrics: base,
    scene: repeatedPrompts,
  },
  {
    short: 'Same cache', chapter: 'technique',
    title: 'Same prompt, same K and V',
    body: [
      `<p>A token's K and V depend on that token and the tokens before it. Every answer starts from the same prompt, so the prompt's K and V are identical in all of them.</p>`,
      `<p>So store them once. With blocks (lesson 5.8) this is easy: every answer's block table points at the same prompt blocks.</p>`,
      `<p>In the toy pool, a ${TOY.prompt}-token prompt fills blocks ${promptBlocksToy.join(', ')}, and answers ${TOY.answers.join(', ')} all point there.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: "${QUOTES.share}".` },
    changes: [['~', `Tables ${TOY.answers.join(', ')}: blocks ${promptBlocksToy.join(', ')}`]],
    metrics: base,
    scene: () => cowScene(sh, { hero: `one prompt, ${TOY.answers.length} tables` }),
  },
  {
    short: 'Ref counts', chapter: 'technique',
    title: 'Count who uses each block',
    body: [
      `<p>Each block keeps a <b>reference count</b>: how many block tables point at it. Here every prompt block has a count of ${sh.ref[promptBlocksToy[0]]}.</p>`,
      `<p>When an answer finishes, its table goes and each of its blocks loses one count. A block returns to the free pool only when its count reaches zero.</p>`,
      `<p>So no answer can free the prompt while another still reads it.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: "${QUOTES.refCount}".` },
    changes: [['+', `Blocks ${promptBlocksToy.join(', ')}: ref ${sh.ref[promptBlocksToy[0]]}`]],
    metrics: base,
    scene: () => cowScene(sh, { hero: `ref ${sh.ref[promptBlocksToy[0]]}: ${TOY.answers.length} tables point here` }),
  },
  {
    short: 'Last block', chapter: 'problem',
    title: 'The prompt\'s last block has room',
    body: [
      `<p>The prompt is ${T(TOY.prompt)}, so its last block, block ${tailBlock}, holds only ${tailFill} of ${TOY.blockTokens} slots.</p>`,
      `<p>Each answer's first token goes into that free room. But the answers pick different tokens, so their K and V differ.</p>`,
      `<p>If they all wrote into the shared block, they would overwrite each other.</p>`,
    ],
    callout: { kind: 'warn', text: `Sharing is safe only while nobody writes. The prompt's full blocks are never written again; the last one is.` },
    changes: [['~', `Block ${tailBlock}: ${tailFill} of ${TOY.blockTokens} slots, shared`]],
    metrics: base,
    scene: () => cowScene(sh, { hero: `block ${tailBlock} has room` }),
  },
  {
    short: 'Copy on write', chapter: 'solution',
    title: 'Copy on write',
    body: [
      `<p>Before writing, an answer checks the block's count. More than one means shared, so it takes a free block, copies the shared one into it, points its own table at the copy and lowers the old count by one. Then it writes.</p>`,
      `<p>In the toy, A copies block ${first[0]} into block ${first[1]}, and B into block ${second[1]}. Now block ${tailBlock}'s count is ${cp.ref[tailBlock]}, so ${lastA} writes into it directly, with no copy.</p>`,
      `<p>Operating systems do the same when a process forks: share until someone writes. One copy is one block, ${fmtBytes(s.blockBytes)} for ${q.name}.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper, for its example of two samples: "${QUOTES.lastWrites}".` },
    changes: [['+', `A: block ${first[0]} copied to ${first[1]}`], ['+', `B: block ${second[0]} copied to ${second[1]}`], ['~', `${lastA}: writes into block ${tailBlock}`]],
    metrics: base,
    scene: () => cowScene(cp, { hero: 'copy only when writing', arrows: true }),
  },
  {
    short: 'Then apart', chapter: 'solution',
    title: 'After that, each answer writes alone',
    body: [
      `<p>From here on, each answer writes only into blocks it owns. New blocks come straight from the pool, as in lesson 5.8.</p>`,
      `<p>The prompt's full blocks, ${fullToy.join(' and ')}, stay shared until the last answer ends. In the toy, the request ends using <b>${s.toyShared} blocks</b> instead of ${s.toyAlone}.</p>`,
      `<p>So sharing covers the whole prompt except its last block, if that block is only partly filled: every answer but the last gets a copy, so ${TOY.answers.length} answers make ${cp.copies.length} copies.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: vLLM shares the prompt's blocks "${QUOTES.exceptLast}".` },
    changes: [['~', `Blocks used: ${s.toyAlone} → ${s.toyShared}`]],
    metrics: base,
    scene: () => cowScene(en, { hero: `${s.toyShared} blocks, not ${s.toyAlone}` }),
  },
  {
    short: 'The count', chapter: 'insight',
    title: 'How much the request saves',
    body: [
      `<p>Back to the real request. The ${fmtInt(ex.prompt)}-token prompt has ${fmtInt(s.promptFull)} full blocks, stored once, and ${s.promptTail} tokens in its last block.</p>`,
      `<p>Each answer owns its copy of that last block plus its own tokens: ${s.promptTail} + ${fmtInt(ex.answerTokens)} = ${fmtInt(s.promptTail + ex.answerTokens)} tokens, ${s.tailBlocks} blocks.</p>`,
      `<p>${fmtInt(s.promptFull)} + ${ex.answers} × ${s.tailBlocks} = <b>${fmtInt(s.shared)} blocks</b> (${fmtGB(s.sharedBytes)}) instead of ${fmtInt(s.alone)}: <b>${pct(s.saved)}</b> saved. The pool now fits ${s.fitShared} such requests instead of ${s.fitAlone}.</p>`,
    ],
    callout: { kind: 'tip', text: `The paper uses the same formula: "${QUOTES.saving}". Its numbers are averages over many requests while serving; ours is one finished request.` },
    changes: [['~', `${fmtInt(s.alone)} → ${fmtInt(s.shared)} blocks`], ['~', `Requests that fit: ${s.fitAlone} → ${s.fitShared}`]],
    metrics: withFit,
    scene: countCard,
  },
  {
    short: 'The paper', chapter: 'case',
    title: 'Case: what the paper measured',
    body: [
      `<p>The paper measured blocks saved on the OPT-13B model. Parallel sampling saved ${PAPER.parallelAlpaca[0]}–${PAPER.parallelAlpaca[1]}% with Alpaca requests (a dataset of short ones) and ${PAPER.parallelShareGpt[0]}–${PAPER.parallelShareGpt[1]}% with ShareGPT (a dataset of chats), whose prompts are longer.</p>`,
      `<p><b>Beam search</b>, which keeps several of the most likely partial answers and extends them, shares answer blocks too: ${PAPER.beamAlpaca[0]}–${PAPER.beamAlpaca[1]}% and ${PAPER.beamShareGpt[0]}–${PAPER.beamShareGpt[1]}%.</p>`,
      `<p>Our ${pct(s.saved)} comes from a long prompt with short answers. With a ${s.sh.prompt}-token prompt and ${s.sh.answerTokens}-token answers, the same formula gives ${pct(s.shortSaved)}.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: "${QUOTES.longPrompts}".` },
    changes: [['+', `Paper: ${PAPER.parallelAlpaca[0]}–${PAPER.parallelShareGpt[1]}% saved by parallel sampling`]],
    metrics: withFit,
    scene: paperRanges,
  },
  {
    short: 'Today', chapter: 'tradeoff',
    title: 'How vLLM does it now',
    body: [
      `<p>The paper's vLLM shared a request's prompt with copy-on-write, as above. vLLM ${VLLM.version}'s code instead runs a request with n answers as n <b>child requests</b>: ordinary requests that each ask for one answer.</p>`,
      `<p>Whether those child requests share the prompt then depends on <b>prefix caching</b>, which shares a prompt between separate requests (lesson 5.23). vLLM's docs say of it: "${QUOTES.fullBlocks}".</p>`,
      `<p>So this lesson's numbers describe the paper's copy-on-write design, not a measured run of vLLM ${VLLM.version}.</p>`,
    ],
    callout: { kind: 'tip', text: `In vLLM, the number of answers per prompt is the sampling setting n.` },
    changes: [['~', `vLLM ${VLLM.version}: n answers → n child requests`]],
    metrics: withFit,
    scene: todayCard,
  },
  {
    short: 'Recap', chapter: 'recap',
    title: 'Recap',
    body: [
      `<ul class="takeaways">
        <li>Several answers to one prompt (parallel sampling) all need the same prompt K and V.</li>
        <li>Store it once: every answer's block table points at the same prompt blocks, and a reference count tracks the sharers.</li>
        <li>The prompt's last block is partly empty. The first answers to write copy it (copy-on-write); the last writes in place.</li>
        <li>Here: ${fmtInt(s.shared)} blocks instead of ${fmtInt(s.alone)}, ${pct(s.saved)} saved. Long prompts save the most; the paper saw ${PAPER.parallelAlpaca[0]}–${PAPER.parallelShareGpt[1]}%.</li>
      </ul>`,
    ],
    callout: { kind: 'next', text: `Next: 5.10 Attention kernels for decode, how attention reads blocks scattered across the pool.` },
    changes: [],
    metrics: withFit,
    scene: () => cowScene(en, { hero: 'shared prompt, own answers' }),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  const models = ['qwen3-8b', 'llama31-8b', 'llama31-70b'];
  el.innerHTML = `
    <h2>Try it: share a prompt</h2>
    <p class="lead">Set a prompt, how many answers and how long each is. Every number uses the lesson's formulas.</p>
    <div class="calc">
      <div>
        <label for="s-model">Model</label>
        <select id="s-model">${models.map((k) => `<option value="${k}">${MODELS[k].name}</option>`).join('')}</select>
        <label for="s-prompt">Prompt: <span class="val" id="s-prompt-v"></span></label>
        <input type="range" id="s-prompt" min="${s.B}" max="${s.p.ctx.max}" step="1" value="${ex.prompt}" />
        <label for="s-n">Answers: <span class="val" id="s-n-v"></span></label>
        <input type="range" id="s-n" min="1" max="${ex.answers * 2}" step="1" value="${ex.answers}" />
        <label for="s-out">Tokens per answer: <span class="val" id="s-out-v"></span></label>
        <input type="range" id="s-out" min="${s.B}" max="${s.p.ctx.main}" step="1" value="${ex.answerTokens}" />
        <label for="s-block">Tokens per block</label>
        <select id="s-block">${BLOCK_CHOICES.map((b) => `<option value="${b}" ${b === s.B ? 'selected' : ''}>${b}</option>`).join('')}</select>
        <fieldset><legend>GPU</legend>
          <div class="radio-row">${Object.entries(GPUS).map(([k, g]) => `<label><input type="radio" name="s-gpu" value="${k}" ${k === 'h100-sxm' ? 'checked' : ''}/>${g.name}</label>`).join('')}</div></fieldset>
        <div class="out" id="s-outp" aria-live="polite"></div>
        <div class="note" id="s-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="s-svg" class="stage" role="img" aria-label="Blocks with and without sharing"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const m = MODELS[$('s-model').value], g = GPUS[el.querySelector('input[name="s-gpu"]:checked').value];
    const P = +$('s-prompt').value, n = +$('s-n').value, O = +$('s-out').value, bt = +$('s-block').value;
    $('s-prompt-v').textContent = fmtTokens(P); $('s-n-v').textContent = fmtInt(n); $('s-out-v').textContent = fmtTokens(O);
    const perTok = bytesPerToken(m, KV_DTYPES.bf16.bytes), room = kvBudget(g.bytes, m.weightBytes), pool = poolBlocks(room, perTok, bt);
    const alone = blocksAlone(P, n, O, bt), shared = blocksShared(P, n, O, bt);
    $('s-outp').innerHTML = [
      ['Blocks, apart', fmtInt(alone)], ['Blocks, shared', fmtInt(shared)],
      ['Saved', `${savedPct(alone, shared).toFixed(1)}%`], ['Requests that fit', `${fmtInt(Math.floor(pool / alone))} → ${fmtInt(Math.floor(pool / shared))}`],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    const note = $('s-note');
    if (room <= 0) { note.className = 'note bad'; note.textContent = `The weights alone (${fmtGB(m.weightBytes)}) don't fit in the ${g.name}'s ${fmtGB(g.bytes)}. Split the model over several GPUs (lesson 5.38).`; }
    else if (P + O > m.maxContext) { note.className = 'note bad'; note.textContent = `Prompt plus answer is ${fmtTokens(P + O)}, more than ${m.name}'s limit of ${fmtTokens(m.maxContext)}.`; }
    else { note.className = 'note'; note.textContent = `${m.name} in BF16: one ${fmtInt(bt)}-token block is ${fmtBytes(perTok * bt)}, and the pool holds ${fmtInt(pool)} blocks. ${copiesMade(P, n, bt) ? `${fmtInt(copiesMade(P, n, bt))} copies of the prompt's last block.` : 'No copies: the prompt ends on a block edge, or there is one answer.'}`; }
    paint($('s-svg'), () => {
      const W = 420, H = 130, L = W - 170, mx = Math.max(alone, 1);
      let inner = t2(12, 24, 'Blocks for this request', { size: 14, weight: 700 });
      [['apart', alone, 'var(--c-wait)'], ['shared', shared, 'var(--c-kv)']].forEach(([lab, v, col], k) => {
        const y = 42 + k * 40;
        inner += t2(12, y + 16, lab, { size: 14 }) + `<rect class="bar" x="90" y="${y}" width="${Math.max(2, (L * v) / mx).toFixed(1)}" height="22" rx="4" fill="${col}"/>` + t2(98 + (L * v) / mx, y + 16, fmtInt(v), { size: 14, weight: 700 });
      });
      const k = labelScaleNow();
      return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner);
    });
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'sharing',
  number: '5.9',
  track: 'Track 5: Inference engineering',
  section: 'B. The KV cache',
  title: 'Sharing without copying',
  summary: `How several answers to one prompt share its KV blocks, and the one block that must be copied.`,
  minutes: 11, // reading time: my estimate, the one number not computed
  level: 'Intermediate',
  nextLesson: '5.10 Attention kernels for decode',
  nextHref: '#/5.10/1',
  metrics: [
    { key: 'answers', label: 'Answers' },
    { key: 'alone', label: 'Blocks, apart' },
    { key: 'shared', label: 'Blocks, shared' },
    { key: 'saved', label: 'Saved' },
    { key: 'fit', label: 'Requests that fit' },
  ],
  legend: [
    { label: 'shared prompt block', color: 'var(--c-kv)' },
    { label: 'answer A', color: 'var(--c-a)' },
    { label: 'answer B', color: 'var(--c-b)' },
    { label: 'answer C', color: 'var(--c-c)' },
    { label: 'answer D', color: 'var(--c-d)' },
    { label: 'free block', color: 'var(--c-free)' },
    { label: 'empty slots', color: 'color-mix(in srgb, var(--c-kv) 22%, transparent)' },
  ],
  goals: [
    { text: 'Why several answers repeat one prompt', step: 1 },
    { text: 'How reference counts make sharing safe', step: 3 },
    { text: 'When a block must be copied', step: 5 },
    { text: 'How much sharing saves, and when', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_cow.py', import.meta.url), 'A toy copy-on-write pool, then the lesson\'s real numbers. Change the prompt or the answers and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/sharing/math.js'),
  },
};
