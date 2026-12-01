// Lesson 5.10: Attention kernels for decode. Every number comes from ./math.js (and 5.7 / 5.8 through it);
// no number is typed here (tests/check-kernels.mjs fails if one is).
import {
  story, quiz, VK, WARPS, H100, CUDA, FD, FA, ONLINE, NOW, QUERY_HEADS, QUOTES, TOY, TURNS, MODELS, GPUS, KV_DTYPES, SOURCES, CHECKED,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, kernelFor, fmtInt, fmtGB, fmtTokens,
} from './math.js';
import { makeIso, box, pill, pillStep, text, wire, flow, labelScaleNow } from '../../js/iso.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const q = s.q, B = TOY.blockTokens, run = s.run, ex = s.exact, sp = s.split;
const WARP_C = ['var(--c-a)', 'var(--c-b)', 'var(--c-c)', 'var(--c-d)'];
const T = (n) => fmtTokens(n);
const f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3);
const metric = (v, tone, sub) => ({ v, tone, sub });
const bytes = (n) => `${fmtInt(n)} bytes`;
const ranges = TOY.table.map((b, k) => [k * B + TOY.values[0], (k + 1) * B]); // token positions in each block
const range = (k) => `${ranges[k][0]} to ${ranges[k][1]}`;
const last = TOY.values[TOY.values.length - 1];
const maxEntry = TOY.table.indexOf(s.toyMaxBlock);
const turnsOf = (w) => s.turns.map((x, e) => (x === w ? e : -1)).filter((e) => e >= 0);
const tr = run.trace;
const R = TOY.table.map((_, k) => range(k));
const firstTwo = [turnsOf(s.turns[0]), turnsOf(s.turns[1])];
const ORD = ['first', 'second', 'third', 'fourth'];

// ---------- scenes ----------------------------------------------------------

// One new token (its query) reads every earlier key and value of its chat.
function wholeCache() {
  const iso = makeIso({ scale: 21, ox: 200, oy: 170 });
  const L = 18, D = 1.3, H = 0.9, gap = 0.6, qx = L + 2;
  let out = box(iso, { x: 0, y: 0, z: 0, w: L, d: D, h: H, color: 'var(--c-k)', cls: 'pop', shadow: 0.5 });
  out += box(iso, { x: 0, y: D + gap, z: 0, w: L, d: D, h: H, color: 'var(--c-v)', cls: 'pop', delay: 0.1, shadow: 0.5 });
  out += box(iso, { x: qx, y: D / 2, z: 0, w: 1.3, d: 1.3, h: 2, color: 'var(--c-user)', cls: 'pop', delay: 0.2, shadow: 0.5 });
  out += flow(iso, [[qx, D / 2 + 0.6, 1.5], [L, D / 2, H + 0.5], [0, D / 2, H + 0.5]], { color: 'var(--c-user)', count: 3, dur: 2.8 });
  out += flow(iso, [[qx, D + 0.6, 1.2], [L, D + gap + D / 2, H + 0.4], [0, D + gap + D / 2, H + 0.4]], { color: 'var(--c-user)', count: 3, dur: 2.8 });
  const kFar = iso.p(0, 0, H), vNear = iso.p(L * 0.35, 2 * D + gap, 0), top = iso.p(qx + 0.65, 0.65, 2);
  out += pill(kFar[0] + 20, kFar[1] - 26, `keys: ${T(s.T)}`, { anchor: 'start', swatch: 'var(--c-k)' });
  out += pill(vNear[0] - 20, vNear[1] + 30, `values: ${T(s.T)}`, { anchor: 'end', swatch: 'var(--c-v)' });
  out += pill(top[0] + 24, top[1] + 6, 'new token: one query', { swatch: 'var(--c-user)', anchor: 'start' });
  out += pill(560, 470, `${fmtGB(s.readChat)} read for one new token`, { hero: true });
  out += pill(560, 470 + pillStep() + 8, `all ${q.layers} layers, every head`, { minor: true });
  return out;
}

// The toy pool: 8 blocks of 4 tokens. The chat's three blocks are coloured; the kernel reads them in table order.
const GRID = { cols: 4, S: 1.6, G: 0.5, H: 1.2 };
const cellXY = (b) => [(b % GRID.cols) * (GRID.S + GRID.G), Math.floor(b / GRID.cols) * (GRID.S + GRID.G)];

function tableCard(x0, yMid) {
  const W = 290, H = 100;
  let inner = t2(12, 24, 'Block table', { size: 14, weight: 700 });
  inner += t2(12, 54, 'block', { size: 14, cls: 'muted' }) + t2(12, 84, 'tokens', { size: 14, cls: 'muted' });
  TOY.table.forEach((b, k) => {
    const x = 80 + k * 68;
    inner += `<rect class="cell" x="${x}" y="36" width="58" height="26" rx="5"/>` + t2(x + 29, 54, String(b), { size: 15, weight: 700, anchor: 'middle' });
    inner += t2(x + 29, 84, R[k], { size: 14, anchor: 'middle' });
  });
  const k = labelScaleNow();
  return card(x0, yMid - (H * k) / 2, W, H, inner);
}

function poolScene({ hero, path = true }) {
  const iso = makeIso({ scale: 30, ox: 600, oy: 175 });
  const { cols, S, H } = GRID, rows = Math.ceil(TOY.poolBlocks / cols), step = S + GRID.G;
  let out = box(iso, { x: -0.5, y: -0.5, z: -0.3, w: cols * step + 0.5, d: rows * step + 0.5, h: 0.3, color: 'var(--c-plate)', shadow: 0.6 });
  const order = [...Array(TOY.poolBlocks).keys()].sort((a, b) => { const [ax, ay] = cellXY(a), [bx, by] = cellXY(b); return ax + ay - (bx + by); });
  for (const b of order) {
    const [x, y] = cellXY(b), used = TOY.table.includes(b);
    const h = used ? H : H * 0.25;
    out += box(iso, { x, y, z: 0, w: S, d: S, h, color: used ? 'var(--c-k)' : 'var(--c-free)', cls: used ? 'thin pop' : 'thin', delay: 0.03 * b });
    const tp = iso.p(x + S / 2, y + S / 2, h);
    out += text(tp[0], tp[1] + 5, String(b), { anchor: 'middle', size: 14, weight: 700, cls: 'num' });
  }
  if (path) {
    const pts = TOY.table.map((b) => { const [x, y] = cellXY(b); return [x + S / 2, y + S / 2, H + 0.5]; });
    out += wire(iso, pts, { arrow: true }) + flow(iso, pts, { color: 'var(--c-user)', count: 2, dur: 3 });
  }
  const front = iso.p(cols * step, rows * step, 0);
  out += pill(front[0] - 20, front[1] + 34, `toy pool: ${TOY.poolBlocks} blocks of ${B} tokens`, { minor: true });
  const back = iso.p(0, 0, H);
  out += pill(back[0], back[1] - 70, hero, { hero: true });
  out += tableCard(30, 300);
  return out;
}

// The toy's twelve scores as bars, grouped by block; the largest is marked.
function scoresCard({ hero }) {
  const W = 410, H = 186, base = 136, unit = 22, bw = 22, gapIn = 5, gapOut = 26;
  let inner = t2(14, 26, `Scores of the ${T(TOY.scores.length)}, block by block`, { size: 14, weight: 700 });
  let x = 22;
  TOY.table.forEach((b, k) => {
    const x0 = x;
    for (let i = k * B; i < (k + 1) * B; i++) {
      const sc = TOY.scores[i], h = Math.max(3, sc * unit), top = sc === s.toyBlockMax;
      inner += `<rect class="bar" x="${x}" y="${base - h}" width="${bw}" height="${h}" rx="3" fill="${top ? 'var(--accent)' : 'var(--c-k)'}"/>`;
      inner += t2(x + bw / 2, base - h - 6, String(sc), { size: 14, weight: top ? 700 : 400, anchor: 'middle' });
      x += bw + gapIn;
    }
    inner += `<line class="leader" x1="${x0}" y1="${base + 8}" x2="${x - gapIn}" y2="${base + 8}"/>`;
    inner += t2((x0 + x - gapIn) / 2, base + 30, `block ${b}`, { size: 14, weight: 600, anchor: 'middle' });
    x += gapOut;
  });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 290 - (H * k) / 2, W, H, inner);
  out += pill(450, 290 - (H * k) / 2 - 36, hero, { hero: true });
  return out;
}

// One thread block: four warps take the table's blocks in turns (the design doc's example of six blocks).
function turnsCard() {
  const W = 410, H = 84 + WARPS * 27;
  let inner = t2(14, 26, `One thread block: ${VK.threads} threads, ${WARPS} warps`, { size: 14, weight: 700 });
  inner += t2(14, 56, 'table entries', { size: 14, cls: 'muted' });
  s.turns.forEach((w, e) => {
    const x = 124 + e * 46;
    inner += `<rect class="bar" x="${x}" y="38" width="40" height="26" rx="5" fill="${WARP_C[w]}"/>` + t2(x + 20, 56, String(e), { size: 14, weight: 700, anchor: 'middle', cls: 'num' });
  });
  for (let w = 0; w < WARPS; w++) {
    const y = 94 + w * 27;
    inner += `<rect class="bar" x="14" y="${y - 12}" width="14" height="14" rx="3" fill="${WARP_C[w]}"/>`;
    inner += t2(36, y, `warp ${w}: entries ${turnsOf(w).join(' and ')}`, { size: 14 });
  }
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, `${WARPS} warps take the blocks in turns`, { hero: true });
  return out;
}

// vLLM's original kernel: every score waits in shared memory; then max, sum, weights, output.
function sharedCard() {
  const n = TOY.scores.length, cw = 27, x0 = 84, W = x0 + n * cw + 12, H = 190;
  let inner = t2(14, 26, 'Shared memory of one thread block', { size: 14, weight: 700 });
  inner += t2(14, 60, 'scores', { size: 14, cls: 'muted' }) + t2(14, 106, 'weights', { size: 14, cls: 'muted' });
  for (let i = 0; i < n; i++) {
    const x = x0 + i * cw, top = TOY.scores[i] === ex.m;
    inner += `<rect class="cell${top ? ' shared' : ''}" x="${x}" y="42" width="${cw - 4}" height="26" rx="4"/>` + t2(x + (cw - 4) / 2, 60, String(TOY.scores[i]), { size: 14, weight: 600, anchor: 'middle' });
    const h = Math.max(2, ex.weights[i] * 90);
    inner += `<rect class="bar" x="${x + 5}" y="${124 - h}" width="${cw - 14}" height="${h}" rx="2" fill="var(--c-user)"/>`;
  }
  inner += t2(14, 150, `max ${ex.m}, sum ${f3(ex.l)}: weight = e^(score − ${ex.m}) ÷ ${f3(ex.l)}`, { size: 14 });
  inner += t2(14, 176, `output = Σ weight × value = ${f2(ex.out)}`, { size: 14, weight: 700 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, `all scores first, then softmax`, { hero: true });
  return out;
}

// The H100's SMs, with the ones that get a thread block coloured.
function smGrid(threadBlocks, { hero, note }) {
  const n = H100.sms, rows = 6, cols = Math.ceil(n / rows), c = 14, g = 4;
  const busy = Math.min(threadBlocks, n);
  const W = 24 + cols * (c + g) - g, H = 52 + rows * (c + g);
  let inner = t2(12, 28, `${H100.name}: ${n} SMs`, { size: 14, weight: 700 });
  for (let i = 0; i < n; i++) {
    const x = 12 + (i % cols) * (c + g), y = 42 + Math.floor(i / cols) * (c + g);
    inner += `<rect class="${i < busy ? 'bar' : 'cell'}" x="${x}" y="${y}" width="${c}" height="${c}" rx="3"${i < busy ? ' fill="var(--c-weights)"' : ''}/>`;
  }
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
  out += pill(450, 280 + (H * k) / 2 + 30, note, {});
  return out;
}

// Online softmax on the toy: the running max, the factor, the running sums.
function onlineCard() {
  const W = 420, rowH = 30, H = 96 + tr.length * rowH;
  const cols = [14, 92, 140, 222, 306];
  let inner = t2(14, 26, 'Online softmax: one block at a time', { size: 14, weight: 700 });
  ['read', 'max', 'factor', 'sum l', 'weighted o'].forEach((h, j) => { inner += t2(cols[j], 52, h, { size: 14, cls: 'muted' }); });
  tr.forEach((r, i) => {
    const y = 80 + i * rowH, grew = i > 0 && r.m > r.before;
    if (grew) inner += `<rect class="cell shared" x="8" y="${y - 20}" width="${W - 16}" height="${rowH - 2}" rx="5"/>`;
    const factor = i === 0 ? '—' : `×${f3(r.scale)}`;
    [`block ${TOY.table[i]}`, String(r.m), factor, f3(r.l), f3(r.o)].forEach((v, j) => { inner += t2(cols[j], y, v, { size: 14, weight: j === 2 && grew ? 700 : 400 }); });
  });
  inner += t2(14, H - 14, `output = o ÷ l = ${f3(run.o)} ÷ ${f3(run.l)} = ${f2(run.out)}`, { size: 14, weight: 700 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, `one pass, same output: ${f2(run.out)}`, { hero: true });
  return out;
}

// Split into pieces (one per toy block), each with its own max, sum and output; then combine.
function splitCard({ hero }) {
  const W = 430, H = 206, pw = 126;
  let inner = t2(14, 26, 'Each piece alone, then one combine step', { size: 14, weight: 700 });
  sp.parts.forEach((p, j) => {
    const x = 14 + j * (pw + 12);
    inner += `<rect class="cell" x="${x}" y="38" width="${pw}" height="92" rx="8"/>`;
    inner += t2(x + 10, 58, `block ${TOY.table[j]}`, { size: 14, weight: 700 });
    inner += t2(x + 10, 78, `max ${p.m}`, { size: 14 }) + t2(x + 10, 98, `sum ${f3(p.l)}`, { size: 14 }) + t2(x + 10, 118, `output ${f2(p.out)}`, { size: 14 });
    inner += `<line class="leader" x1="${x + pw / 2}" y1="130" x2="${W / 2}" y2="146"/>`;
  });
  inner += t2(14, 168, `weights: ${sp.rescaled.map(f3).join(' + ')} = ${f3(sp.L)}`, { size: 14 });
  inner += t2(14, 194, `output = Σ output × weight ÷ ${f3(sp.L)} = ${f2(sp.out)}`, { size: 14, weight: 700 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, hero, { hero: true });
  return out;
}

// vLLM's rule on three cases.
function ruleCard() {
  const cases = [[1, s.T], [s.fit, s.T], [1, 2 * VK.oneMax]].map(([c, t]) => ({ c, t, r: kernelFor(c, s.heads, t, s.B) }));
  const W = 430, rowH = 30, H = 76 + cases.length * rowH, cols = [14, 66, 150, 316];
  let inner = t2(14, 26, `vLLM's rule (v${VK.version}), ${q.name}: ${s.heads} query heads`, { size: 14, weight: 700 });
  ['chats', 'tokens', 'kernel', 'thread blocks'].forEach((h, j) => { inner += t2(cols[j], 52, h, { size: 14, cls: 'muted' }); });
  cases.forEach(({ c, t, r }, i) => {
    const y = 80 + i * rowH;
    [fmtInt(c), fmtInt(t), r.v1 ? 'no split' : `split: ${fmtInt(r.pieces)} pieces`, fmtInt(r.threadBlocks)].forEach((v, j) => {
      inner += t2(cols[j], y, v, { size: 14, weight: j === 3 ? 700 : 400 });
    });
  });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, `one chat: ${s.unsplit} → ${fmtInt(s.one.threadBlocks)} thread blocks`, { hero: true });
  out += pill(450, 280 + (H * k) / 2 + 30, `pieces of ${VK.piece} tokens`, {});
  return out;
}

// One block's keys for one head, as vLLM lays them out: each row is one slice (the same 8 values of
// every token, side by side). Four slices and the last are drawn.
function layoutCard() {
  const c = 17, gx = 142, shown = [0, 1, 2, 3, s.slices - 1];
  const W = gx + s.B * c + 11, H = 182;
  let inner = t2(14, 24, `One block's keys, one head: ${bytes(s.blockKeyBytes)}`, { size: 14, weight: 700 });
  inner += t2(14, 46, `one row: ${s.B} tokens, ${VK.readBytes} bytes each`, { size: 14, cls: 'muted' });
  shown.forEach((r, i) => {
    const y = 56 + i * c + (i === shown.length - 1 ? 14 : 0);
    inner += t2(14, y + 12, `values ${r * s.x + 1}–${(r + 1) * s.x}`, { size: 14, weight: r === 0 ? 700 : 400 });
    for (let t = 0; t < s.B; t++) {
      const x = gx + t * c;
      inner += r === 0
        ? `<rect class="bar" x="${x}" y="${y}" width="${c - 3}" height="${c - 3}" rx="2" fill="${WARP_C[0]}"/>`
        : `<rect class="cell" x="${x}" y="${y}" width="${c - 3}" height="${c - 3}" rx="2"/>`;
    }
  });
  inner += t2(gx + (s.B * c) / 2, 56 + (shown.length - 1) * c + 10, '⋮', { size: 14, anchor: 'middle', cls: 'muted' });
  const k = labelScaleNow(), y0 = 265 - (H * k) / 2, y1 = 265 + (H * k) / 2;
  let out = card(450 - (W * k) / 2, y0, W, H, inner);
  out += pill(450, y0 - 36, `one warp read: ${bytes(s.sliceBytes)} in a row`, { hero: true });
  out += pill(450, y1 + 30, `this layout: ${s.txSlice} transactions of ${CUDA.transaction} bytes`, {});
  out += pill(450, y1 + 30 + pillStep() + 8, `token after token: ${s.txApart} transactions`, { tone: 'warn' });
  return out;
}

function todayCard() {
  const W = 410, rowH = 42, rows = [
    [`vLLM ${NOW.version}`, `backends ${NOW.backends.join(', ')}`],
    ['Transformers', 'decode path: flash_attn_with_kvcache'],
    ['FlashAttention', `num_splits; blocks a multiple of ${FA.pageMultiple} tokens`],
    ['Flash-Decoding', `up to ${FD.speedup}× faster on very long sequences`],
  ];
  const H = 40 + rows.length * rowH;
  let inner = t2(14, 26, 'Where the ideas live now', { size: 14, weight: 700 });
  rows.forEach(([a, b], i) => { inner += t2(14, 54 + i * rowH, a, { size: 14, weight: 700 }) + t2(14, 72 + i * rowH, b, { size: 14 }); });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, 'same ideas, other kernels', { hero: true });
  return out;
}

// ---------- steps -----------------------------------------------------------

const withRead = { tokens: metric(fmtInt(s.T), '', 'tokens in the chat'), read: metric(fmtGB(s.readChat), 'bad', 'K and V, all layers') };
const withOut = { ...withRead, out: metric(f2(ex.out), 'good', 'toy output') };
const idle = { ...withOut, teams: metric(`${s.unsplit}`, 'bad', 'one per query head'), sms: metric(`≤ ${s.unsplit} of ${H100.sms}`, 'bad') };
const busy = { ...withOut, teams: metric(fmtInt(s.one.threadBlocks), 'good', `${s.one.pieces} pieces × ${s.heads} heads`), sms: metric(`all ${H100.sms}`, 'good') };

const steps = [
  {
    short: 'Read it all', chapter: 'problem',
    title: 'One new token reads the whole cache',
    body: [
      `<p>Back to the support bot from lesson 5.7, on ${q.name}. Every token it writes runs attention in every layer: the new token's <b>query</b> is compared with the <b>key</b> of every token so far, and the results decide how much of each token's <b>value</b> to take.</p>`,
      `<p>Attention runs in parallel <b>heads</b>. In one head, a token's query, key and value are ${q.headDim} numbers each: score = q·k ÷ √${q.headDim} for every token, <b>softmax</b> turns the scores into weights that add up to one, and the output is the weighted sum of the values. ${q.name}'s ${s.heads} query heads share ${q.kvHeads} key-value heads (lesson 5.7).</p>`,
      `<p>So for a chat of ${T(s.T)}, one new token reads every cached key and value: ${fmtInt(s.T)} tokens × ${q.kvHeads} KV heads × ${q.layers} layers, <b>${fmtGB(s.readChat)}</b>. The code that does this reading is the <b>attention kernel</b>: a function that runs on the GPU.</p>`,
    ],
    callout: { kind: 'insight', text: `In decode, each chat brings one query per head, and it faces a long list of keys that grows by one every step.` },
    changes: [['+', `one query against ${T(s.T)}`], ['~', `${fmtGB(s.readChat)} read per new token`]],
    metrics: withRead,
    scene: wholeCache,
  },
  {
    short: 'Scattered', chapter: 'problem',
    title: 'Its blocks are scattered',
    body: [
      `<p>Since lesson 5.8, a chat's K and V live in blocks of ${s.B} tokens, anywhere in the pool. The kernel gets the chat's <b>block table</b> and reads the blocks in table order.</p>`,
      `<p>Our toy: a chat of ${T(TOY.scores.length)} in blocks of ${B}. Its table says ${TOY.table.join(', ')}: tokens ${R[0]} are in pool block ${TOY.table[0]}, tokens ${R[1]} in pool block ${TOY.table[1]}, tokens ${R[2]} in pool block ${TOY.table[2]}.</p>`,
      `<p>Inside a block the tokens sit side by side. Between blocks the kernel jumps: it reads the table entry (the table sits in GPU memory too), then the block it names, <code>block_table[block_idx]</code> in vLLM's code. Lesson 5.8 gave the price: in the paper's test, attention got ${s.kernelSlow[0]}–${s.kernelSlow[1]}% slower than FasterTransformer's kernel.</p>`,
    ],
    callout: { kind: 'tip', text: `Hugging Face's docs on the same design: "${QUOTES.hfScattered}".` },
    changes: [['+', `Block table: ${TOY.table.join(', ')}`]],
    metrics: withRead,
    scene: () => poolScene({ hero: `read in table order: ${TOY.table.join(', ')}` }),
  },
  {
    short: 'Every score', chapter: 'problem',
    title: 'Softmax needs every score',
    body: [
      `<p>In the toy, the scores are given (in a real head each is q·k ÷ √${q.headDim}). To keep it small, each value is one number: the token's position, ${TOY.values[0]} to ${last}. So the output is the average position, weighted by attention.</p>`,
      `<p>A weight is e<sup>score − m</sup> ÷ l. Here m is the largest score: subtracting it keeps every e<sup>x</sup> at one or below, so nothing overflows, and the weights come out the same. And l is the sum of all the e<sup>score − m</sup>.</p>`,
      `<p>Both m and l need every score. The largest, ${s.toyBlockMax}, is in pool block ${s.toyMaxBlock}, the ${ORD[maxEntry]} block read. So no weight is final until the last block has been read.</p>`,
    ],
    callout: { kind: 'warn', text: `That is the problem for a kernel that reads one block at a time: the weights of the first block read depend on blocks it has not read yet.` },
    changes: [['+', `largest score: ${s.toyBlockMax}, in pool block ${s.toyMaxBlock}`]],
    metrics: withRead,
    scene: () => scoresCard({ hero: `the largest score is in block ${s.toyMaxBlock}` }),
  },
  {
    short: 'Thread blocks', chapter: 'technique',
    title: 'One thread block per head',
    body: [
      `<p>A GPU runs thousands of <b>threads</b> at once; a thread is one stream of instructions. The ${H100.name} has <b>${H100.sms} SMs</b> (streaming multiprocessors), the processors that run them. Work is cut into <b>thread blocks</b>: teams of threads that run together on one SM and share its fast on-chip memory, called <b>shared memory</b>. Inside a team, threads move in groups of ${VK.warp}, called <b>warps</b>.</p>`,
      `<p>vLLM's original kernel gives each query head of each chat one thread block of ${VK.threads} threads, ${WARPS} warps. ${q.name} has ${s.heads} query heads, so one chat makes ${s.unsplit} thread blocks.</p>`,
      `<p>The warps take the table's blocks in turns. With ${TURNS.blocks} blocks: warp ${s.turns[0]} reads entries ${firstTwo[0].join(' and ')}, warp ${s.turns[1]} reads ${firstTwo[1].join(' and ')}, and so on. A warp handles a whole block at once: ${s.B} tokens' keys, ${s.group} threads per token.</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's design doc: "${QUOTES.warpBlock}".` },
    changes: [['+', `${s.unsplit} thread blocks per chat`], ['+', `${WARPS} warps per thread block`]],
    metrics: withRead,
    scene: turnsCard,
  },
  {
    short: 'Keep all', chapter: 'solution',
    title: 'Keep every score, then softmax',
    body: [
      `<p>vLLM's original kernel solves this the direct way. Each warp writes its block's scores into shared memory. When all blocks are done, the thread block finds the largest score, turns each score into e<sup>score − m</sup>, adds them up and divides.</p>`,
      `<p>Only then do the warps read the value blocks and add up weight × value. In the toy: m = ${ex.m}, l = ${f3(ex.l)}, and the output is <b>${f2(ex.out)}</b>.</p>`,
      `<p>Keys are read once and values once. The price is room: every score waits in shared memory, ${VK.scoreBytes} bytes each.</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's design doc: "${QUOTES.allTokens}"` },
    changes: [['+', `scores in shared memory: ${VK.scoreBytes} bytes each`], ['~', `toy output: ${f2(ex.out)}`]],
    metrics: withOut,
    scene: sharedCard,
  },
  {
    short: 'Idle GPU', chapter: 'problem',
    title: 'One long chat leaves the GPU idle',
    body: [
      `<p>One thread block per query head per chat. A full batch of ${s.fit} chats makes ${fmtInt(s.batch.threadBlocks)} thread blocks: plenty for ${H100.sms} SMs.</p>`,
      `<p>But one long chat alone makes only <b>${s.unsplit} thread blocks</b>. At least <b>${s.idle} of the ${H100.sms} SMs</b> get no attention work, while each of those ${s.unsplit} works through all ${T(s.T)} of its head's keys and values.</p>`,
      `<p>Long chats make this common: the longer each chat, the fewer fit in memory, and the more each thread block has to read.</p>`,
    ],
    callout: { kind: 'warn', text: `The Flash-Decoding authors saw the same in FlashAttention (a widely used fast attention kernel), which splits work by batch and query only: when the batch is smaller than the number of SMs, "${QUOTES.smallPart}".` },
    changes: [['~', `${s.unsplit} thread blocks for ${H100.sms} SMs`]],
    metrics: idle,
    scene: () => smGrid(s.unsplit, { hero: `${s.idle} of ${H100.sms} SMs idle`, note: `one chat: ${s.unsplit} thread blocks` }),
  },
  {
    short: 'Online', chapter: 'technique',
    title: 'Online softmax: fix the past as you go',
    body: [
      `<p>Softmax can be done in one pass. Keep three running numbers: the largest score so far, m; the sum of e<sup>score − m</sup>, l; and the weighted sum of e<sup>score − m</sup> × value, o.</p>`,
      `<p>When a block brings a larger max, every old term was computed against the old m. Multiply l and o by e<sup>old m − new m</sup> and they are right again; then add the new block's terms.</p>`,
      `<p>Toy: after pool block ${TOY.table[0]}, m = ${tr[0].m}, l = ${f3(tr[0].l)}. Pool block ${TOY.table[1]} has a ${tr[1].blockMax}, so l and o are multiplied by e<sup>${tr[0].m} − ${tr[1].m}</sup> = ${f3(tr[1].scale)} before its terms go in. Pool block ${TOY.table[2]}'s max is ${tr[2].blockMax}, not above ${tr[1].m}: factor ${f3(tr[2].scale)}. At the end, o ÷ l = <b>${f2(run.out)}</b>, the same output.</p>`,
    ],
    callout: { kind: 'insight', text: `The running max and sum is the "online normalizer" of ${ONLINE.authors} (${ONLINE.year}). FlashAttention's code rescales its running sum and output the same way when the max grows.` },
    changes: [['~', `pool block ${TOY.table[1]}: l and o × ${f3(tr[1].scale)}`], ['~', `same output: ${f2(run.out)}`]],
    metrics: idle,
    scene: onlineCard,
  },
  {
    short: 'Split', chapter: 'solution',
    title: 'Split the chat, then combine',
    body: [
      `<p>Since softmax can be built up in parts, one chat's keys need not go through one thread block. Cut the chat into <b>pieces</b>, give each piece its own thread block, and let each compute its own max, sum and output.</p>`,
      `<p>A small second step combines them. Let M be the largest of the pieces' maxes. A piece's weight is its own sum × e<sup>its max − M</sup>, and the output is Σ piece output × weight, divided by the total weight. Toy, one piece per block: weights ${sp.rescaled.map(f3).join(', ')}, total ${f3(sp.L)}; outputs ${sp.parts.map((p) => f2(p.out)).join(', ')} combine to <b>${f2(sp.out)}</b>.</p>`,
      `<p><b>Flash-Decoding</b> (${FD.year}) does this: split K and V into chunks, compute each chunk's attention in parallel, then combine. Each piece stores its max and sum as one number, the <b>log-sum-exp</b>: max + ln sum. That is enough, since e<sup>log-sum-exp − M</sup> = sum × e<sup>max − M</sup>, the weight.</p>`,
    ],
    callout: { kind: 'insight', text: `Flash-Decoding: "${QUOTES.lse}"` },
    changes: [['+', `${sp.parts.length} pieces, one combine step`], ['~', `same output: ${f2(sp.out)}`]],
    metrics: idle,
    scene: () => splitCard({ hero: `pieces combined: ${f2(sp.out)}` }),
  },
  {
    short: 'vLLM split', chapter: 'insight',
    title: 'When vLLM splits',
    body: [
      `<p>vLLM's original kernel comes in two versions: ${VK.whole}, one thread block per head, and ${VK.split}, which splits each chat into pieces of <b>${VK.piece} tokens</b> and then runs a reduce kernel that uses each piece's max and sum, as above. One ${q.name} chat of ${T(s.T)}: ${s.one.pieces} pieces × ${s.heads} heads = <b>${fmtInt(s.one.threadBlocks)} thread blocks</b> instead of ${s.unsplit}, enough for all ${H100.sms} SMs.</p>`,
      `<p>The rule (v${VK.version}): use ${VK.whole} if the longest chat is at most ${T(VK.oneMax)} and either the whole chat fits in one piece or chats × query heads is above ${VK.enoughWork}; otherwise ${VK.split}. Our ${s.fit} chats give ${fmtInt(s.batch.work)}: no split.</p>`,
      `<p>Above ${T(VK.oneMax)} it always splits. A thread block can only use its own SM's shared memory, at most ${H100.smemKB} KB on an H100. Kept whole, a chat's scores take ${VK.scoreBytes} bytes per token: ${bytes(s.oneMaxScoreBytes)} at ${T(VK.oneMax)}, and ${bytes(s.longScoreBytes)} for ${s.longModel.name}'s longest chat (${T(s.longModel.maxContext)}), more than twice that limit. A piece's scores always take ${bytes(s.pieceScoreBytes)}.</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's code: "${QUOTES.enoughWork}". And: "${QUOTES.shortage}"` },
    changes: [['~', `one chat: ${s.unsplit} → ${fmtInt(s.one.threadBlocks)} thread blocks`], ['+', `pieces of ${VK.piece} tokens`]],
    metrics: busy,
    scene: ruleCard,
  },
  {
    short: 'Layout', chapter: 'technique',
    title: 'How a block is laid out',
    body: [
      `<p>The GPU reads memory in ${CUDA.transaction}-byte pieces. NVIDIA's CUDA guide: a warp's reads cost one <b>transaction</b> per ${CUDA.transaction}-byte piece they touch, so reads that sit side by side are cheapest.</p>`,
      `<p>vLLM's original kernel (v${VK.version}) cuts each token's key into ${VK.readBytes}-byte pieces of ${s.x} values (BF16), and stores a block's keys slice by slice: the first slice holds the first ${s.x} values of every token, the next slice the next ${s.x}, and so on, ${s.slices} slices in all. A pair of threads reads one token's piece, ${s.perThread} bytes each, so the warp's ${VK.warp} threads read one whole slice: <b>${bytes(s.sliceBytes)} in a row</b>, ${s.txSlice} transactions. It repeats this for each of the ${s.slices} slices.</p>`,
      `<p>Stored token after token, the same ${s.B} pieces would sit ${bytes(s.keyBytes)} apart: ${s.txApart} transactions instead of ${s.txSlice}, each fetching ${CUDA.transaction} bytes for a ${VK.readBytes}-byte read. Values are stored the other way round: for each of the ${q.headDim} numbers in a head, the block's tokens sit together, so one ${VK.readBytes}-byte read gives that number for ${s.vTokens} tokens.</p>`,
    ],
    callout: { kind: 'tip', text: `In that layout, each layer's key cache for our pool would be one array of shape [${s.shape.join(', ')}]: blocks, KV heads, slices, tokens, values (vLLM ${NOW.version} lays blocks out differently, lesson 5.13). vLLM's design doc: the layout lets "${QUOTES.neighbours}".` },
    changes: [['+', `slices of ${VK.readBytes} bytes per token`], ['~', `one warp read: ${bytes(s.sliceBytes)}`]],
    metrics: busy,
    scene: layoutCard,
  },
  {
    short: 'Today', chapter: 'case',
    title: 'Case: the kernels in use now',
    body: [
      `<p>vLLM marks its kernel doc as historical: "${QUOTES.historical}" In vLLM ${NOW.version}, attention runs through backends such as ${NOW.backends.join(' and ')}; the FlashAttention backend gets each step's block table and a maximum number of splits.</p>`,
      `<p>Hugging Face Transformers' docs describe a decode path built on FlashAttention's <code>flash_attn_with_kvcache</code>, which reads the cache through a block table. Its <code>num_splits</code> sets the split: "${QUOTES.splitKV}" Zero lets it choose. FlashAttention's docs (v${FA.version}) require paged blocks to be a multiple of ${FA.pageMultiple} tokens, far bigger than the paper's ${s.B} (lesson 5.8).</p>`,
      `<p>The Flash-Decoding authors measured up to <b>${FD.speedup}× faster</b> decoding than the methods they compared (${FD.baselines.join(', ')}) on ${FD.model}, for very long sequences (${FD.shortest} to ${FD.longestK}k tokens, batch of one). In an attention-only test on an ${FD.microGpu}, their attention ran up to ${FD.attnSpeedup}× faster than FlashAttention.</p>`,
      `<p><b>MLA decode (DeepSeek-V2, FlashMLA).</b> MLA, multi-head latent attention, is DeepSeek-V2's way of shrinking the cache. DeepSeek-V2 changes what the cache stores: "${QUOTES.mlaLatent}". The FlashMLA README gives the decode kernel the same loop shape as the kernels above: "${QUOTES.mlaLoop}" Our reading: this is the same split-and-combine idea, applied to a smaller cache, so the lesson's maths holds; the sources do not say how FlashMLA splits its work inside.</p>`,
    ],
    callout: { kind: 'tip', text: `Transformers' docs: that kernel "${QUOTES.hfDecode}".` },
    changes: [['+', 'block tables and splits in FlashAttention and vLLM backends']],
    metrics: busy,
    scene: todayCard,
  },
  {
    short: 'Recap', chapter: 'recap',
    title: 'Recap',
    body: [
      `<ul class="takeaways">
        <li>Each new token reads every key and value of its chat: ${fmtGB(s.readChat)} for ${T(s.T)} of ${q.name}. With blocks, the kernel walks the block table.</li>
        <li>Softmax needs the max and the sum of every score. vLLM's original kernel keeps every score in shared memory; online softmax rescales its running sums when the max grows.</li>
        <li>One thread block per head leaves most SMs idle for a single long chat (${s.unsplit} for ${H100.sms}). Splitting into pieces fills the GPU (${fmtInt(s.one.threadBlocks)}); each piece's max and sum make the combine exact.</li>
        <li>Inside a block, keys sit in ${VK.readBytes}-byte slices, so a warp reads ${bytes(s.sliceBytes)} in a row.</li>
      </ul>`,
    ],
    callout: { kind: 'next', text: `Next: 5.11 Continuous batching with a token budget, how a server mixes requests at every step.` },
    changes: [],
    metrics: busy,
    scene: () => splitCard({ hero: 'read in pieces, combine exactly' }),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  const models = Object.keys(QUERY_HEADS);
  el.innerHTML = `
    <h2>Try it: one decode step</h2>
    <p class="lead">Pick a batch. See which kernel vLLM's rule (v${VK.version}) picks and how much of the ${H100.name} it keeps busy.</p>
    <div class="calc">
      <div>
        <label for="k-model">Model</label>
        <select id="k-model">${models.map((m) => `<option value="${m}">${MODELS[m].name}</option>`).join('')}</select>
        <label for="k-chats">Chats in the batch: <span class="val" id="k-chats-v"></span></label>
        <input type="range" id="k-chats" min="1" max="${s.fit * 2}" step="1" value="1" />
        <label for="k-tokens">Tokens per chat: <span class="val" id="k-tokens-v"></span></label>
        <input type="range" id="k-tokens" min="${s.B}" max="${q.maxContext}" step="${s.B}" value="${s.T}" />
        <div class="out" id="k-out" aria-live="polite"></div>
        <div class="note" id="k-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="k-svg" class="stage" role="img" aria-label="SMs with work"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const gpu = GPUS['h100-sxm'];
  const update = () => {
    const key = $('k-model').value, m = MODELS[key], heads = QUERY_HEADS[key];
    $('k-tokens').max = m.maxContext;
    const chats = +$('k-chats').value, tokens = Math.min(+$('k-tokens').value, m.maxContext);
    $('k-chats-v').textContent = fmtInt(chats); $('k-tokens-v').textContent = fmtTokens(tokens);
    const r = kernelFor(chats, heads, tokens, s.B);
    const perTok = bytesPerToken(m, KV_DTYPES.bf16.bytes), room = kvBudget(gpu.bytes, m.weightBytes);
    const pool = poolBlocks(room, perTok, s.B), need = chats * blocksFor(tokens, s.B);
    const fits = room > 0 && need <= pool;
    $('k-out').innerHTML = [
      ['Kernel', r.v1 ? 'no split' : `split: ${fmtInt(r.pieces)} pieces`],
      ['Thread blocks', fmtInt(r.threadBlocks)],
      ['SMs with work', !fits ? 'none: the batch does not fit' : r.threadBlocks >= H100.sms ? `all ${H100.sms}` : `at most ${fmtInt(r.threadBlocks)} of ${H100.sms}`],
      ['Scores per thread block', bytes(r.scoreBytes)],
      ['K and V read this step', fmtGB(chats * tokens * perTok)],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    const note = $('k-note');
    if (room <= 0) { note.className = 'note bad'; note.textContent = `The weights alone (${fmtGB(m.weightBytes)}) don't fit in the ${gpu.name}. Split the model over several GPUs (lesson 5.38).`; }
    else if (need > pool) { note.className = 'note bad'; note.textContent = `These chats need ${fmtInt(need)} blocks of ${s.B} tokens, but the pool holds ${fmtInt(pool)} (lesson 5.8).`; }
    else if (r.v1 && r.pieces > 1) { note.className = 'note'; note.textContent = `Chats × query heads = ${fmtInt(r.work)}, above ${VK.enoughWork}: enough thread blocks without splitting.`; }
    else if (r.v1) { note.className = 'note'; note.textContent = `One piece of ${VK.piece} tokens covers each chat, so there is nothing to split, and little to read.`; }
    else { note.className = 'note'; note.textContent = tokens > VK.oneMax ? `Over ${T(VK.oneMax)}: vLLM always splits, so the scores fit in shared memory.` : `Chats × query heads = ${fmtInt(r.work)}, not above ${VK.enoughWork}: split to give the SMs work.`; }
    paint($('k-svg'), () => smGrid(fits ? r.threadBlocks : 0, { hero: fits ? `${fmtInt(r.threadBlocks)} thread blocks` : 'this batch does not fit', note: !fits ? 'see the note' : r.threadBlocks >= H100.sms ? `every SM can have work` : `${H100.sms - r.threadBlocks} SMs idle` }));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'attention-kernels',
  number: '5.10',
  track: 'Track 5: Inference engineering',
  section: 'B. The KV cache',
  title: 'Attention kernels for decode',
  summary: `How a decode kernel reads a chat's scattered blocks, gets softmax right across them, and splits a long chat over the GPU.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate',
  nextLesson: '5.11 Continuous batching with a token budget',
  nextHref: '#/5.11/1',
  metrics: [
    { key: 'tokens', label: 'Chat length' },
    { key: 'read', label: 'Read per new token' },
    { key: 'out', label: 'Toy output' },
    { key: 'teams', label: 'Thread blocks' },
    { key: 'sms', label: 'SMs with work' },
  ],
  legend: [
    { label: 'key', color: 'var(--c-k)' },
    { label: 'value', color: 'var(--c-v)' },
    { label: 'new token\'s query', color: 'var(--c-user)' },
    { label: 'largest score', color: 'var(--accent)' },
    { label: 'SM with work', color: 'var(--c-weights)' },
    { label: 'free block', color: 'var(--c-free)' },
  ],
  goals: [
    { text: 'How a decode kernel walks scattered blocks', step: 2 },
    { text: 'Why softmax needs every score, and two ways around it', step: 3 },
    { text: 'Why one long chat leaves the GPU idle, and how splitting fixes it', step: 6 },
    { text: 'How a block is laid out so a warp reads it in one sweep', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_kernels.py', import.meta.url), 'The toy three ways (keep every score, online, split and combine), then vLLM\'s rule on real batches. Change the scores and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/attention-kernels/math.js'),
  },
};
