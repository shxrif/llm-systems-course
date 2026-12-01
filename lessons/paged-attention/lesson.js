// Lesson 5.8: PagedAttention. Every number comes from ./math.js (and lesson 5.7's math.js through it);
// no number is typed here (tests/check-paged.mjs fails if one is).
import {
  story, quiz, PAPER, QUOTES, VLLM, HF_PAGE_DEFAULT, TOY, BLOCK_CHOICES, MODELS, GPUS, KV_DTYPES, SOURCES, GB, CHECKED,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, lastBlockEmpty,
  fmtInt, fmtGB, fmtBytes, fmtTokens,
} from './math.js';
import { makeIso, box, pill, pillStep, text, leader, wire, flow, esc, labelScaleNow } from '../../js/iso.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { tower } from '../kv-cache/lesson.js';

const s = story();
const q = s.q, gpu = s.gpu;
const CHAT = { A: 'var(--c-a)', B: 'var(--c-b)', C: 'var(--c-c)', D: 'var(--c-d)' };
const T = (n) => fmtTokens(n);
const metric = (v, tone, sub) => ({ v, tone, sub });

// ---------- small 2D helpers (cards scale with the labels, so they stay readable on phones) ----------

export const t2 = (x, y, str, { size = 14, weight = 400, anchor = 'start', cls = '' } = {}) =>
  `<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}" class="${cls}">${esc(str)}</text>`;
export function card(x0, y0, W, H, inner, cls = '') {
  const k = labelScaleNow();
  return `<g class="pop ${cls}"><g transform="translate(${x0} ${y0}) scale(${k})"><rect class="card-bg" x="0" y="0" width="${W}" height="${H}" rx="12"/>${inner}</g></g>`;
}

// ---------- scenes ----------------------------------------------------------

// One strip of KV memory with three reservations and the gaps between them (shapes, not to scale).
function wastes() {
  const iso = makeIso({ scale: 19, ox: 170, oy: 190 });
  const parts = [
    ['used', 4, 'A'], ['reserved', 3], ['never', 2], ['gap', 2.6],
    ['used', 3, 'B'], ['reserved', 2], ['never', 2.5], ['gap', 1.4],
    ['used', 3.5, 'C'], ['reserved', 1.5], ['never', 1], ['gap', 2],
  ];
  const D = 3, H = 1.2, total = parts.reduce((a, p) => a + p[1], 0);
  let out = box(iso, { x: -0.4, y: -0.4, z: -0.3, w: total + 0.8, d: D + 0.8, h: 0.3, color: 'var(--c-plate)', shadow: 0.5 });
  let x = 0;
  const first = {};
  for (const [kind, w, who] of parts) {
    const o = { x, y: 0, z: 0, w, d: D, h: H };
    if (kind === 'used') out += box(iso, { ...o, color: CHAT[who], cls: 'thin pop' });
    else if (kind === 'reserved') out += box(iso, { ...o, cls: 'reserved' });
    else if (kind === 'never') out += box(iso, { ...o, cls: 'hatch' });
    else out += box(iso, { ...o, h: 0.12, cls: 'ghost' });
    if (!first[kind]) first[kind] = { x: x + w / 2, top: kind === 'gap' ? 0.12 : H };
    x += w;
  }
  // label the first reserved part, the second "never used" part and the first gap
  const neverB = parts.slice(0, 7).reduce((a, p) => a + p[1], 0) - parts[6][1] / 2;
  const r = iso.p(first.reserved.x, 0, H), n = iso.p(neverB, 0, H), g = iso.p(first.gap.x, D, first.gap.top);
  out += leader(r, [r[0] - 20, r[1] - 58]) + pill(r[0] - 20, r[1] - 58, 'reserved: not written yet', { anchor: 'end' });
  out += leader(n, [n[0] + 20, n[1] - 58]) + pill(n[0] + 20, n[1] - 58, 'internal: never used', { anchor: 'start' });
  out += leader(g, [g[0], g[1] + 62]) + pill(g[0], g[1] + 62, 'external: gap too small', {});
  const top = iso.p(0, 0, H);
  out += pill(top[0] + 60, top[1] - 120, 'three kinds of waste', { hero: true });
  const end = iso.p(total, D, 0);
  out += text(end[0] - 10, end[1] + 34, 'shapes, not to scale', { anchor: 'end', size: 14, cls: 'muted' });
  return out;
}

// The real pool: equal blocks, all free at the start (a few drawn).
function poolOfBlocks() {
  const iso = makeIso({ scale: 26, ox: 470, oy: 150 });
  const cols = 8, rows = 5, S = 1.3, G = 0.35, H = 0.9;
  let out = box(iso, { x: -0.5, y: -0.5, z: -0.3, w: cols * (S + G) + 0.65, d: rows * (S + G) + 0.65, h: 0.3, color: 'var(--c-plate)', shadow: 0.6 });
  for (let d = 0; d < cols + rows - 1; d++) {
    for (let r = 0; r < rows; r++) {
      const c = d - r;
      if (c < 0 || c >= cols) continue;
      const hl = r === 0 && c === 0;
      out += box(iso, { x: c * (S + G), y: r * (S + G), z: 0, w: S, d: S, h: H, color: hl ? 'var(--c-kv)' : 'var(--c-free)', cls: 'thin pop', delay: 0.01 * d });
    }
  }
  const one = iso.p(S / 2, 0, H);
  out += leader(one, [one[0] - 30, one[1] - 60]) + pill(one[0] - 30, one[1] - 60, `one block: ${s.B} tokens, ${fmtBytes(s.blockBytes)}`, { hero: true });
  const front = iso.p(cols * (S + G), rows * (S + G), 0);
  out += pill(front[0], front[1] + 30, `pool: ${fmtInt(s.pool)} blocks (${cols * rows} shown)`, {});
  return out;
}

// The toy pool: 24 blocks on a plate. A used block is drawn full height: the coloured part holds tokens,
// the light part is empty slots. Free blocks are low and pale. Next to it, each chat's block table.
const GRID = { cols: 6, S: 1.5, G: 0.4, H: 1.3 };
const cellXY = (b) => [(b % GRID.cols) * (GRID.S + GRID.G), Math.floor(b / GRID.cols) * (GRID.S + GRID.G)];

function tableCard(snap, x0, yMid) {
  const ids = TOY.chats.map((c) => c.id).filter((id) => snap.chats[id].started);
  const rowH = 30, W = 176, H = 40 + ids.length * rowH;
  let inner = t2(12, 24, 'Block tables', { size: 14, weight: 700 });
  ids.forEach((id, k) => {
    const c = snap.chats[id], y = 36 + k * rowH;
    inner += `<rect class="bar" x="12" y="${y + 4}" width="14" height="14" rx="3" fill="${CHAT[id]}"/>` + t2(32, y + 16, id, { size: 14, weight: 700 });
    if (c.done) { inner += t2(52, y + 16, 'done', { size: 14, cls: 'muted' }); return; }
    c.table.forEach((b, j) => {
      const bx = 52 + j * 30;
      inner += `<rect class="cell" x="${bx}" y="${y}" width="26" height="22" rx="4"/>` + t2(bx + 13, y + 16, String(b), { size: 14, weight: 600, anchor: 'middle' });
    });
  });
  const k = labelScaleNow();
  return card(x0, yMid - (H * k) / 2, W, H, inner);
}

function poolScene(snap, { hero, reader = null, mark = [] } = {}) {
  const iso = makeIso({ scale: 28, ox: 600, oy: 200 });
  const { cols, S, H } = GRID, rows = Math.ceil(TOY.poolBlocks / cols), step = GRID.S + GRID.G;
  let out = box(iso, { x: -0.5, y: -0.5, z: -0.3, w: cols * step + 0.6, d: rows * step + 0.6, h: 0.3, color: 'var(--c-plate)', shadow: 0.6 });
  const order = [...Array(TOY.poolBlocks).keys()].sort((a, b) => { const [ax, ay] = cellXY(a), [bx, by] = cellXY(b); return ax + ay - (bx + by); });
  for (const b of order) {
    const [x, y] = cellXY(b), who = snap.owner[b];
    let h = H * 0.25;
    if (mark.includes(b)) out += box(iso, { x: x - 0.14, y: y - 0.14, z: 0, w: S + 0.28, d: S + 0.28, h: 0.04, cls: 'mark' });
    if (!who) out += box(iso, { x, y, z: 0, w: S, d: S, h, color: 'var(--c-free)', cls: 'thin' });
    else {
      const f = snap.fill[b] / TOY.blockTokens;
      h = H;
      out += box(iso, { x, y, z: 0, w: S, d: S, h: H * f, color: CHAT[who], cls: 'thin pop', delay: 0.02 * b });
      if (f < 1) out += box(iso, { x, y, z: H * f, w: S, d: S, h: H * (1 - f), cls: 'reserved' });
    }
    const top = iso.p(x + S / 2, y + S / 2, h);
    out += text(top[0], top[1] + 5, String(b), { anchor: 'middle', size: 14, weight: 700, cls: 'num' });
  }
  if (reader) {
    const pts = snap.chats[reader].table.map((b) => { const [x, y] = cellXY(b); return [x + S / 2, y + S / 2, H + 0.4]; });
    out += wire(iso, pts, { arrow: true }) + flow(iso, pts, { color: 'var(--c-user)', count: 2, dur: 3.2 });
  }
  const front = iso.p(cols * step, rows * step, 0);
  out += pill(front[0], front[1] + 30, `toy pool: ${TOY.poolBlocks} blocks of ${TOY.blockTokens} tokens`, { minor: true });
  const back = iso.p(0, 0, H);
  out += pill(back[0] + 60, back[1] - 64, hero, { hero: true });
  const left = iso.p(0, rows * step, 0);
  out += tableCard(snap, 16, (back[1] + left[1]) / 2 + 40);
  return out;
}

// The paper's memory result as a bar: the part of KV memory that held real tokens in earlier systems.
function paperCard() {
  const W = 300, H = 150, lo = parseFloat(PAPER.usedLow), hi = parseFloat(PAPER.usedHigh), L = W - 24;
  let inner = t2(12, 24, 'KV memory holding real tokens', { size: 14, weight: 700 });
  inner += t2(12, 52, 'earlier systems (a range)', { size: 14 });
  inner += `<rect class="track" x="12" y="62" width="${L}" height="16" rx="4"/>`;
  inner += `<rect class="bar" x="${(12 + L * lo / 100).toFixed(1)}" y="62" width="${(L * (hi - lo) / 100).toFixed(1)}" height="16" rx="3" fill="var(--c-kv)"/>`;
  inner += t2(12 + L * hi / 100 + 6, 75, `${PAPER.usedLow}–${PAPER.usedHigh}%`, { size: 14, weight: 700 });
  inner += t2(12, 108, 'vLLM: waste only in each', { size: 14 });
  inner += t2(12, 126, "chat's last block", { size: 14 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 120 - (H * k) / 2, W, H, inner);
  const below = 120 + (H * k) / 2;
  out += pill(450, below + 40, `${PAPER.batchOracle}× and ${PAPER.batchMax}× more requests at once`, { hero: true });
  out += pill(450, below + 40 + pillStep() + 16, `${PAPER.speedLow}–${PAPER.speedHigh}× throughput (headline)`, {});
  return out;
}

// Block size: the worst last block (one token written) for three sizes, drawn to scale with each other.
function sizesScene() {
  const iso = makeIso({ scale: 22, ox: 230, oy: 120 });
  const U = 10.5 / s.sizes[s.sizes.length - 1].tokens; // world units per token
  const kk = labelScaleNow();
  let out = '', bottom = 0;
  s.sizes.forEach((z, k) => {
    const y = k * 4.5, L = z.tokens * U, w1 = Math.max(U, 0.18);
    out += box(iso, { x: 0, y, z: 0, w: w1, d: 1.4, h: 1, color: 'var(--c-kv)', cls: 'thin pop' });
    out += box(iso, { x: w1, y, z: 0, w: L - w1, d: 1.4, h: 1, cls: 'reserved' });
    const e = iso.p(L, y + 0.7, 0.5);
    out += pill(e[0] + 16, e[1], `${z.tokens} tokens: ≤ ${fmtBytes(z.wasteMax)} empty`, { anchor: 'start' });
    bottom = Math.max(bottom, e[1] + 22 * kk, iso.p(0, y + 1.4, 0)[1]);
  });
  const W = 300, rows = s.sizes.length, H = 44 + rows * 26;
  let inner = t2(12, 22, `For ${T(s.ctx.main)} of ${q.name}`, { size: 14, weight: 700 });
  inner += t2(12, 40, 'tokens', { size: 13, cls: 'muted' }) + t2(110, 40, 'most empty', { size: 13, cls: 'muted' }) + t2(212, 40, 'entries', { size: 13, cls: 'muted' });
  s.sizes.forEach((z, k) => {
    const y = 62 + k * 26;
    inner += t2(12, y, `${z.tokens}`, { size: 14, weight: 700 }) + t2(110, y, fmtBytes(z.wasteMax), { size: 14 }) + t2(212, y, fmtInt(z.entries), { size: 14 });
  });
  out += card(16, bottom + 24, W, H, inner, 'minor'); // below the bars; phones skip it (the labels carry the waste)
  const sliver = iso.p(0, 0.7, 1);
  out += text(sliver[0] - 14, sliver[1] - 6, 'one token (drawn wider)', { anchor: 'end', size: 14, cls: 'muted minor' });
  const top = iso.p(0, 0, 1);
  out += pill(top[0] + 40, top[1] - 40 * kk, 'bigger blocks: more empty slots', { hero: true });
  return out;
}

// ---------- steps -----------------------------------------------------------

const snapT = s.snap.tables, snapG = s.snap.grow, snapR = s.snap.reuse;
const A = snapT.chats.A.table, Bt = snapT.chats.B.table, C = snapT.chats.C.table;
const g = snapG.chats.A, gLast = g.tokens - (g.table.length - 1) * s.B, gEmpty = g.table.length * s.B - g.tokens;
const bLen = TOY.chats.find((c) => c.id === 'B').tokens;
const D0 = snapR.chats.D.table[0], A4 = snapR.chats.A.table[snapR.chats.A.table.length - 1], C4 = snapR.chats.C.table[snapR.chats.C.table.length - 1];
const fitAtMax = s.fitAtMax;
const [z0, z1, z2] = s.sizes;

const reservedMetrics = {
  block: metric('none', '', 'one piece per chat'),
  empty: metric(fmtGB(s.reservedEmptyPerChat), 'bad', `${s.k.reservedEmptyPct}% of each reservation`),
  fit: metric(`${s.fitReserved}`, 'bad'),
};
const base = { block: metric(`${s.B}`, '', 'tokens'), pool: metric(fmtInt(s.pool)) };
const withChat = { ...base, perChat: metric(`${s.perChat}`, '', `for ${T(s.ctx.main)}`) };
const withEmpty = { ...withChat, empty: metric(`≤ ${s.wasteSlotsMax} slots`, 'good', fmtBytes(s.wasteMax)) };
const withFit = { ...withEmpty, fit: metric(`${s.fitPaged}`, 'good', `was ${s.fitReserved}`) };

const steps = [
  {
    short: 'Reserved', chapter: 'problem',
    title: 'Reserved, and mostly empty',
    body: [
      `<p>Lesson 5.7 ended here. ${q.name} on one ${gpu.name} reserves room for each chat's longest allowed length, ${T(s.ctx.max)}, so only <b>${s.fitReserved}</b> chats fit.</p>`,
      `<p>If those chats use ${T(s.ctx.main)} each, <b>${s.k.reservedEmptyPct}%</b> of what they reserved sits empty while others wait.</p>`,
      `<p>Real servers lost memory the same way. In the PagedAttention paper's experiments, earlier serving systems kept real tokens in only <b>${PAPER.usedLow}% to ${PAPER.usedHigh}%</b> of their KV cache memory.</p>`,
    ],
    callout: { kind: 'warn', text: `Reserved memory is not used, but no other chat can use it either.` },
    changes: [['~', `Reserve ${fmtInt(s.ctx.max)} tokens per chat`], ['-', `Chats that fit: ${s.fitReserved}`]],
    metrics: reservedMetrics,
    scene: () => tower({ chats: s.fitReserved, chatBytes: s.k.chatMax, waiting: true, reservedUsedFrac: s.ctx.main / s.ctx.max, note: `used ${s.k.reservedUsedPct}% · empty ${s.k.reservedEmptyPct}%` }),
  },
  {
    short: 'Three wastes', chapter: 'problem',
    title: 'Three kinds of waste',
    body: [
      `<p>A reservation is one unbroken piece of memory, sized before the answer is written. The paper names three ways that wastes memory:</p>`,
      `<ul class="takeaways"><li><b>Reserved:</b> room for tokens not written yet. It may fill later, but no other chat can use it now.</li><li><b>Internal fragmentation:</b> room inside a reservation that is never used, because the chat ended early.</li><li><b>External fragmentation:</b> free gaps between reservations, each too small for a new chat, even when together they would be enough.</li></ul>`,
      `<p>Gaps pile up as chats of different lengths start and finish all day. In the Python cell below, when one reservation ends there are ${s.strip.free} free slots, but the biggest single gap is ${s.strip.biggest}, so a chat needing ${s.strip.need} still waits.</p>`,
    ],
    callout: { kind: 'insight', text: `Fragmentation is memory wasted by how it was cut up: unused inside a reservation (internal), or free but split into gaps too small to use (external).` },
    changes: [['+', 'Reserved slots'], ['+', 'Internal and external fragmentation']],
    metrics: reservedMetrics,
    scene: wastes,
  },
  {
    short: 'Blocks', chapter: 'technique',
    title: 'Cut the cache into equal blocks',
    body: [
      `<p>PagedAttention borrows an old idea from operating systems: split memory into equal <b>pages</b> that can sit anywhere.</p>`,
      `<p>Here the KV cache is split into <b>blocks</b> of ${s.B} tokens (the paper's default). Counted across all of ${q.name}'s layers, one block takes ${s.B} × ${fmtInt(s.perToken)} bytes = <b>${fmtBytes(s.blockBytes)}</b>.</p>`,
      `<p>The ${fmtGB(s.budget)} of room (at most: the engine also needs working memory) becomes a pool of up to <b>${fmtInt(s.pool)} blocks</b>, all free at the start.</p>`,
    ],
    callout: { kind: 'tip', text: `Engines use both words: vLLM says block, Hugging Face transformers says page (and counts a page per layer). Same idea.` },
    changes: [['+', `Blocks of ${s.B} tokens, ${fmtBytes(s.blockBytes)} each`], ['+', `A pool of ${fmtInt(s.pool)} blocks`]],
    metrics: base,
    scene: poolOfBlocks,
  },
  {
    short: 'Block table', chapter: 'technique',
    title: 'Each chat keeps a block table',
    body: [
      `<p>Each chat keeps a short list, its <b>block table</b>. Chat A's says: my first block is pool block ${A[0]}, my second is block ${A[1]}, my third is block ${A[2]}.</p>`,
      `<p>To the model, a chat's tokens are one long run. In memory, its blocks can sit anywhere in the pool. The table links the two, like an operating system's <b>page table</b>, which maps a program's (virtual) addresses to real (physical) memory. Token t of a chat lives in table entry t ÷ ${s.B} (rounded down), at slot t mod ${s.B} (the remainder); both count from zero.</p>`,
      `<p>The picture is a toy pool of ${TOY.poolBlocks} blocks. Chats A, B and C started together, and our toy hands out the lowest free block, so their blocks take turns.</p>`,
    ],
    callout: { kind: 'insight', text: `A chat's blocks never need to sit side by side. That is what makes every free block usable.` },
    changes: [['+', `Chat A: blocks ${A.join(', ')}`], ['+', `Chat B: blocks ${Bt.join(', ')}`], ['+', `Chat C: blocks ${C.join(', ')}`]],
    metrics: withChat,
    scene: () => poolScene(snapT, { hero: `A's table: ${A.join(' → ')}`, reader: 'A' }),
  },
  {
    short: 'On demand', chapter: 'solution',
    title: 'Take a block only when needed',
    body: [
      `<p>A chat takes a new block only when its last block is full. So every block it holds is full, except the last.</p>`,
      `<p>In the toy, each chat now has ${g.tokens} tokens: ${g.table.length - 1} full blocks, and ${gLast} tokens in the last one, with ${gEmpty} slots still empty.</p>`,
      `<p>For ${q.name}, that empty part is at most ${s.wasteSlotsMax} token slots, <b>${fmtBytes(s.wasteMax)}</b> per chat. The reservation wasted ${fmtGB(s.reservedEmptyPerChat)}.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: vLLM "${QUOTES.withinOneBlock}".` },
    changes: [['~', `Empty per chat: ${fmtGB(s.reservedEmptyPerChat)} → at most ${fmtBytes(s.wasteMax)}`]],
    metrics: withEmpty,
    scene: () => poolScene(snapG, { hero: 'waste: last block only' }),
  },
  {
    short: 'Reuse', chapter: 'solution',
    title: 'Finished blocks go straight back',
    body: [
      `<p>Chat B finished at ${bLen} tokens. Its blocks ${Bt.join(', ')} went back to the pool at once.</p>`,
      `<p>New chat D took block ${D0}. When A and C each needed a new block, they took blocks ${A4} and ${C4}: B's old ones.</p>`,
      `<p>Every block is the same size, so any free block fits any chat. No gap is ever too small, so external fragmentation is gone.</p>`,
      `<p>Chat A's token ${s.addr.token} now lives in entry ${s.addr.entry} of its table, which is pool block ${s.addr.block}: one of B's old blocks.</p>`,
    ],
    callout: { kind: 'tip', text: `When no free block is left, a chat must wait or be paused. Lesson 5.13 covers who.` },
    changes: [['-', `Chat B done: blocks ${Bt.join(', ')} freed`], ['+', `Chat D: block ${D0}`], ['+', `Chats A and C: blocks ${A4} and ${C4}`]],
    metrics: withEmpty,
    scene: () => poolScene(snapR, { hero: `B's old: ${Bt.join(', ')}`, mark: Bt }),
  },
  {
    short: 'Fit', chapter: 'insight',
    title: 'How many chats fit now',
    body: [
      `<p>A chat of ${T(s.ctx.main)} needs ${fmtInt(s.ctx.main)} ÷ ${s.B} = <b>${s.perChat} blocks</b>.</p>`,
      `<p>${fmtInt(s.pool)} ÷ ${s.perChat} = <b>${s.fitPaged} chats</b>, instead of ${s.fitReserved} with reservations.</p>`,
      `<p>And the server never had to guess any chat's length. Each chat holds only the blocks it has filled.</p>`,
    ],
    callout: { kind: 'insight', text: `${s.fitPaged} is the count lesson 5.7 found for chats of exactly ${T(s.ctx.main)}. Blocks reach it without knowing lengths in advance.` },
    changes: [['~', `Chats that fit: ${s.fitReserved} → ${s.fitPaged}`]],
    metrics: withFit,
    scene: () => tower({ chats: s.fitPaged, chatBytes: s.k.chatMain, hero: 'chats', showFree: true }),
  },
  {
    short: 'The paper', chapter: 'case',
    title: 'Case: what the paper measured',
    body: [
      `<p>The authors built <b>vLLM</b> on this idea. They compared it with NVIDIA's FasterTransformer and with Orca, which they re-built themselves because it was not public.</p>`,
      `<p>Memory first: with the OPT-13B model, vLLM ran <b>${PAPER.batchOracle}×</b> as many requests at once as an Orca that knew every answer's length in advance, and <b>${PAPER.batchMax}×</b> as many as one that always reserved the model's maximum.</p>`,
      `<p>Then speed: at the same latency (the wait for an answer), vLLM handled ${PAPER.speedLow} to ${PAPER.speedHigh} times the requests per second, the paper's headline. Our ${s.fitPaged} chats instead of ${s.fitReserved} is a count like the memory result, not a speed.</p>`,
    ],
    callout: { kind: 'warn', text: `More chats in memory is not the same as more speed. Throughput also depends on compute and on scheduling (lessons 5.11 to 5.16).` },
    changes: [['+', `OPT-13B: ${PAPER.batchOracle}× and ${PAPER.batchMax}× more requests at once`], ['+', `Headline: ${PAPER.speedLow}–${PAPER.speedHigh}× throughput at the same latency`]],
    metrics: withFit,
    scene: paperCard,
  },
  {
    short: 'Block size', chapter: 'tradeoff',
    title: 'How big should a block be?',
    body: [
      `<p>Bigger blocks mean shorter block tables and bigger pieces of work for the GPU. But a chat's last block can then hold more empty slots.</p>`,
      `<p>For ${q.name}, the most one chat can waste is ${fmtBytes(z0.wasteMax)} with ${z0.tokens}-token blocks, ${fmtBytes(z1.wasteMax)} with ${z1.tokens} and ${fmtBytes(z2.wasteMax)} with ${z2.tokens}. A chat of ${T(s.ctx.main)} needs ${z0.entries}, ${z1.entries} or ${z2.entries} table entries.</p>`,
      `<p>The paper found ${PAPER.shareGptBest[0]} to ${PAPER.shareGptBest[1]} best on ShareGPT's long chats, but only ${PAPER.alpacaGood[0]} and ${PAPER.alpacaGood[1]} worked well on Alpaca's shorter requests, and chose ${PAPER.defaultBlock}. vLLM ${VLLM.version} uses ${VLLM.defaultBlock} when you don't set a size, and Hugging Face transformers uses ${HF_PAGE_DEFAULT}.</p>`,
    ],
    callout: { kind: 'tip', text: `Hugging Face's docs put it plainly: "${QUOTES.hfPage}."` },
    changes: [['~', `Blocks of ${z1.tokens}: up to ${fmtBytes(z1.wasteMax)} empty per chat`], ['~', `Blocks of ${z2.tokens}: up to ${fmtBytes(z2.wasteMax)}`]],
    metrics: { ...withFit, block: metric(`${s.B}`, '', `vLLM ${VLLM.version}: ${VLLM.defaultBlock}`) },
    scene: sizesScene,
  },
  {
    short: 'The price', chapter: 'tradeoff',
    title: 'The price: reading through a table',
    body: [
      `<p>Attention now reads a chat's K and V block by block, in table order. The GPU program that does this is the attention <b>kernel</b> (a kernel is one small program the GPU runs for one operation).</p>`,
      `<p>In the paper's kernel test, reading the block table, extra branches and chats of different lengths made it ${PAPER.kernelSlowLow}–${PAPER.kernelSlowHigh}% slower than FasterTransformer's. The authors judged this small, as the overhead "${QUOTES.onlyAttention}".</p>`,
      `<p>Lesson 5.10 shows how attention kernels read scattered blocks fast.</p>`,
    ],
    callout: { kind: 'insight', text: `The paper: "${QUOTES.despite}".` },
    changes: [['~', `Attention kernel: ${PAPER.kernelSlowLow}–${PAPER.kernelSlowHigh}% slower (paper)`]],
    metrics: withFit,
    scene: () => poolScene(snapR, { hero: 'reads in table order', reader: 'A' }),
  },
  {
    short: 'Limits', chapter: 'tradeoff',
    title: 'What blocks cannot do',
    body: [
      `<p>Blocks remove waste. They do not add memory.</p>`,
      `<p>If every chat really used its full ${T(s.ctx.max)}, there was nothing to save: ${fitAtMax} chats fit with blocks, the same as reserving.</p>`,
      `<p>And a full pool is still full. New chats wait, or a running one is paused (lesson 5.13).</p>`,
      `<p>Long contexts are where reserving fails worst: ${s.longModel.name} reserving its ${T(s.longModel.maxContext)} limit needs ${fmtGB(s.longPerChat)} per chat, so only ${s.longFit} chats fit on one ${gpu.name}. If real chats are shorter than the limit, blocks give back the unused part; if they really reach it, only ${s.longFit} fit either way.</p>`,
    ],
    callout: { kind: 'next', text: `Next lesson: several answers to one prompt (parallel samples) can share its blocks instead of each storing a copy.` },
    changes: [['~', `Chats of ${fmtInt(s.ctx.max)} tokens: ${fitAtMax} fit either way`]],
    metrics: { ...base, perChat: metric(fmtInt(blocksFor(s.ctx.max, s.B)), '', `for ${T(s.ctx.max)}`), empty: metric(`${lastBlockEmpty(s.ctx.max, s.B)} slots`), fit: metric(`${fitAtMax}`, 'bad', 'same as reserving') },
    scene: () => tower({ chats: fitAtMax, chatBytes: s.k.chatMax, waiting: true, hero: 'chats' }),
  },
  {
    short: 'Recap', chapter: 'recap',
    title: 'Recap',
    body: [
      `<ul class="takeaways">
        <li>Reserving each chat's maximum leaves memory empty: ${s.k.reservedEmptyPct}% here. Earlier systems in the paper kept real tokens in only ${PAPER.usedLow}–${PAPER.usedHigh}% of their KV memory.</li>
        <li>PagedAttention splits the cache into equal blocks. Each chat's block table points to blocks anywhere in the pool.</li>
        <li>A chat takes a block only when its last one is full, so it wastes at most one block's empty slots: ${fmtBytes(s.wasteMax)} for ${q.name}.</li>
        <li>Finished chats return their blocks at once, and equal sizes leave no unusable gaps.</li>
        <li>Here: ${s.fitPaged} chats instead of ${s.fitReserved}. Block size trades table length against empty slots.</li>
      </ul>`,
    ],
    callout: { kind: 'next', text: `Next: 5.9 Sharing without copying. Then 5.10 shows the attention kernel that reads the blocks.` },
    changes: [],
    metrics: withFit,
    scene: () => tower({ chats: s.fitPaged, chatBytes: s.k.chatMain, hero: 'chats' }),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  const models = ['qwen3-8b', 'llama31-8b', 'llama31-70b']; // models whose every layer keeps every token
  el.innerHTML = `
    <h2>Try it: reserve or use blocks</h2>
    <p class="lead">Pick a model, how much each chat reserves and how much it really uses. Every number uses the lesson's formulas.</p>
    <div class="calc">
      <div>
        <label for="p-model">Model</label>
        <select id="p-model">${models.map((k) => `<option value="${k}">${MODELS[k].name}</option>`).join('')}</select>
        <label for="p-res">Reserved per chat: <span class="val" id="p-res-v"></span></label>
        <input type="range" id="p-res" min="${s.B}" max="${s.ctx.max}" step="${s.B}" value="${s.ctx.max}" />
        <label for="p-use">Really used per chat: <span class="val" id="p-use-v"></span></label>
        <input type="range" id="p-use" min="${s.B}" max="${s.ctx.max}" step="1" value="${s.ctx.main}" />
        <label for="p-block">Tokens per block</label>
        <select id="p-block">${BLOCK_CHOICES.map((b) => `<option value="${b}" ${b === s.B ? 'selected' : ''}>${b}</option>`).join('')}</select>
        <fieldset><legend>Cache numbers</legend>
          <div class="radio-row">${Object.entries(KV_DTYPES).map(([k, d]) => `<label><input type="radio" name="p-dt" value="${k}" ${k === 'bf16' ? 'checked' : ''}/>${d.name} (${d.bytes} B)</label>`).join('')}</div></fieldset>
        <fieldset><legend>GPU</legend>
          <div class="radio-row">${Object.entries(GPUS).map(([k, gg]) => `<label><input type="radio" name="p-gpu" value="${k}" ${k === 'h100-sxm' ? 'checked' : ''}/>${gg.name}</label>`).join('')}</div></fieldset>
        <div class="out" id="p-out" aria-live="polite"></div>
        <div class="note" id="p-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="p-svg" class="stage" role="img" aria-label="Chats that fit, reserving or with blocks"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const m = MODELS[$('p-model').value];
    const resIn = $('p-res'), useIn = $('p-use');
    resIn.max = String(Math.floor(m.maxContext / s.B) * s.B);
    if (+resIn.value > +resIn.max) resIn.value = resIn.max;
    useIn.max = resIn.value;
    if (+useIn.value > +useIn.max) useIn.value = useIn.max;
    const res = +resIn.value, use = +useIn.value, bt = +$('p-block').value;
    const dt = KV_DTYPES[el.querySelector('input[name="p-dt"]:checked').value];
    const gg = GPUS[el.querySelector('input[name="p-gpu"]:checked').value];
    $('p-res-v').textContent = `${fmtTokens(res)} (model max ${fmtInt(m.maxContext)})`;
    $('p-use-v').textContent = fmtTokens(use);
    const perTok = bytesPerToken(m, dt.bytes);
    const room = kvBudget(gg.bytes, m.weightBytes);
    const fitRes = room > 0 ? Math.floor(room / (res * perTok)) : 0;
    const pool = poolBlocks(room, perTok, bt);
    const fitBlk = Math.floor(pool / blocksFor(use, bt));
    const usedRes = Math.round((use / res) * 100), usedBlk = Math.round((use / (blocksFor(use, bt) * bt)) * 100);
    $('p-out').innerHTML = [
      ['Chats that fit, reserving', fmtInt(fitRes)], ['Chats that fit, blocks', fmtInt(fitBlk)],
      ['Real tokens in reservations', `${usedRes}%`], ['Real tokens in blocks', `${usedBlk}%`],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    const note = $('p-note');
    if (room <= 0) {
      note.className = 'note bad';
      note.textContent = `The weights alone (${fmtGB(m.weightBytes)}) don't fit in the ${gg.name}'s ${fmtGB(gg.bytes)}. Split the model over several GPUs (lesson 5.38).`;
    } else {
      note.className = 'note';
      note.textContent = `${m.name}: ${fmtInt(perTok)} bytes per token, so one ${fmtInt(bt)}-token block is ${fmtBytes(perTok * bt)}. Room for the cache: ${fmtGB(room)}, which is ${fmtInt(pool)} blocks. A chat wastes at most ${fmtInt(bt - 1)} slots in its last block.` +
        (fitBlk < fitRes ? ` Blocks fit fewer here: each chat takes whole blocks, so ${fmtTokens(use)} take ${fmtInt(blocksFor(use, bt))} blocks (${fmtInt(blocksFor(use, bt) * bt)} slots).` : '');
    }
    paint($('p-svg'), () => {
      const W = 420, H = 150, L = W - 150, mx = Math.max(fitRes, fitBlk, 1);
      let inner = t2(12, 24, 'Chats that fit', { size: 14, weight: 700 });
      [['reserving', fitRes, 'var(--c-wait)'], ['blocks', fitBlk, 'var(--c-kv)']].forEach(([lab, n, col], k) => {
        const y = 44 + k * 44;
        inner += t2(12, y + 16, lab, { size: 14 });
        inner += `<rect class="bar" x="100" y="${y}" width="${Math.max(2, (L * n) / mx).toFixed(1)}" height="22" rx="4" fill="${col}"/>`;
        inner += t2(108 + (L * n) / mx, y + 16, fmtInt(n), { size: 14, weight: 700 });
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
  id: 'paged-attention',
  number: '5.8',
  track: 'Track 5: Inference engineering',
  section: 'B. The KV cache',
  title: 'PagedAttention',
  summary: `Why reserved memory sits empty, and how equal blocks and block tables give it back.`,
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate',
  nextLesson: '5.9 Sharing without copying',
  nextHref: '#/5.9/1',
  metrics: [
    { key: 'block', label: 'Tokens per block' },
    { key: 'pool', label: 'Blocks in the pool' },
    { key: 'perChat', label: 'Blocks per chat' },
    { key: 'empty', label: 'Empty per chat' },
    { key: 'fit', label: 'Chats that fit' },
  ],
  legend: [
    { label: 'weights', color: 'var(--c-weights)' },
    { label: 'KV cache', color: 'var(--c-kv)' },
    { label: 'chat A', color: 'var(--c-a)' },
    { label: 'chat B', color: 'var(--c-b)' },
    { label: 'chat C', color: 'var(--c-c)' },
    { label: 'chat D', color: 'var(--c-d)' },
    { label: 'free block', color: 'var(--c-free)' },
    { label: 'empty slots', color: 'color-mix(in srgb, var(--c-kv) 22%, transparent)' },
    { label: 'waiting', color: 'var(--c-wait)' },
  ],
  goals: [
    { text: 'Why reserved memory sits empty', step: 2 },
    { text: 'What blocks and block tables are', step: 4 },
    { text: 'Why only the last block wastes space', step: 5 },
    { text: 'How many more chats fit', step: 7 },
    { text: 'How to pick a block size', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_paging.py', import.meta.url), 'A toy block pool, then the lesson\'s real numbers. Change the block size or the chat lengths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/paged-attention/math.js'),
  },
};
