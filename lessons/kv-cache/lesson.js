// Lesson 5.7: Sizing the KV cache. Every number comes from ./math.js; no number is typed here
// (tests/check.mjs fails if one is).
import {
  story, quiz, MODELS, GPUS, KV_DTYPES, SOURCES, GB, KV, UNIT_GAP, VLLM_UTIL, VLLM_EXTENSIBLE_SINCE, CHECKED, LOCKIN, GQA_UPTRAIN_PCT,
  bytesPerTokenLayer, kvBytesForSequence, kvBudget, chatsThatFit,
  fmtInt, fmtGB, fmtGiB, fmtKB, fmtBytes, fmtTokens,
} from './math.js';
import { makeIso, box, pill, pillStep, labelScaleNow, text, leader, wire, flow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';

const s = story();
const q = s.model;
const gpu = s.gpu;
const b16 = KV_DTYPES.bf16.bytes, b8 = KV_DTYPES.fp8.bytes;
const K = 0.16; // tower height units per GB

// ---------- scenes ----------------------------------------------------------

// GPU with its memory stacked on top: weights, working memory, one slab per chat, free space.
// hero: which label the step is about ('chats' | 'room'); note: an extra hero label under the cache.
export function tower(o) {
  const {
    chats = 0, chatBytes = 0, weightsBytes = q.weightBytes, workBytes = 0, g = gpu,
    waiting = false, reservedUsedFrac = null, users = true, hero = null, note = '', showFree = false,
    iso = makeIso({ scale: 20, ox: 545, oy: 300 }),
  } = o;
  let out = '';
  if (users) {
    out += box(iso, { x: -12.5, y: 3, z: 0, w: 8.5, d: 8, h: 0.45, color: 'var(--c-plate)', shadow: 0.5 });
    // one cube per chat while they fit on the platform (36 places); waiting users are a few red cubes
    const cols = 6, shown = Math.min(chats, 30), shownWait = waiting ? Math.min(6, 36 - shown) : 0;
    const cubes = [];
    for (let k = 0; k < shown + shownWait; k++) cubes.push({ cx: -12 + (k % cols) * 1.3, cy: 3.5 + Math.floor(k / cols) * 1.3, wait: k >= shown });
    cubes.sort((a, b) => a.cx + a.cy - (b.cx + b.cy));
    cubes.forEach((c, n) => { out += box(iso, { x: c.cx, y: c.cy, z: 0.45, w: 0.8, d: 0.8, h: 0.8, color: c.wait ? 'var(--c-wait)' : 'var(--c-user)', cls: 'pop', delay: 0.02 * n }); });
    const lp = iso.p(-8.2, 11.5, 0);
    let y = lp[1] + 28;
    out += pill(lp[0], y, `${fmtInt(chats)} chats in memory`, { tone: 'accent', hero: hero === 'chats' });
    y += pillStep() + 8;
    if (chats > shown) { out += text(lp[0], y, `(${shown} shown)`, { anchor: 'middle', size: 14, cls: 'muted' }); y += pillStep() - 4; }
    if (waiting) out += pill(lp[0], y, 'others waiting', { tone: 'warn', swatch: 'var(--c-wait)' });
  }
  // GPU chip
  out += box(iso, { x: 0, y: 0, z: 0, w: 8, d: 8, h: 1, color: 'var(--c-gpu)', shadow: 0.6 });
  const chip = iso.p(8, 8, 0);
  out += pill(chip[0], chip[1] + 30, g.name, {});

  // memory column (weights that don't fit are drawn to the top and labelled with their real size)
  const X = 1.5, Y = 1.5, W = 5, D = 5;
  let z = 1;
  const right = (zz) => { const pt = iso.p(X + W, Y, zz); return [pt[0] + 16, pt[1]]; };
  const tooBig = weightsBytes > g.bytes;
  const wH = Math.min(weightsBytes, g.bytes) / GB * K;
  out += box(iso, { x: X, y: Y, z, w: W, d: D, h: wH, color: tooBig ? 'var(--c-wait)' : 'var(--c-weights)' });
  const wl = right(z + wH / 2);
  out += pill(wl[0], wl[1], `weights ${fmtGB(weightsBytes)}${tooBig ? ': too big' : ''}`, { anchor: 'start', tone: tooBig ? 'warn' : '', swatch: tooBig ? '' : 'var(--c-weights)' });
  z += wH;
  if (workBytes > 0) {
    const hH = workBytes / GB * K;
    out += box(iso, { x: X, y: Y, z, w: W, d: D, h: hH, cls: 'hatch' });
    const hl = right(z + hH / 2); out += pill(hl[0] + 170, hl[1], `working ${fmtGB(workBytes, 1)}`, { anchor: 'start' });
    z += hH;
  }
  const kvStart = z;
  const n = Math.max(0, chats);
  const sh = chatBytes / GB * K;
  if (n > 0 && n <= 120) {
    for (let k = 0; k < n; k++) {
      const color = k % 2 ? 'var(--c-kv)' : 'var(--c-kv2)';
      if (reservedUsedFrac != null) {
        // what the chat really uses, then the part reserved for it that stays empty
        const used = sh * reservedUsedFrac;
        out += box(iso, { x: X, y: Y, z, w: W, d: D, h: used, color, cls: 'thin pop', delay: 0.04 * k });
        out += box(iso, { x: X, y: Y, z: z + used, w: W, d: D, h: sh - used, cls: 'reserved' });
      } else {
        out += box(iso, { x: X, y: Y, z, w: W, d: D, h: sh, color, cls: 'thin pop', delay: Math.min(0.012 * k, 1.2) });
      }
      z += sh;
    }
  } else if (n > 120) {
    out += box(iso, { x: X, y: Y, z, w: W, d: D, h: sh * n, color: 'var(--c-kv)', cls: 'pop' });
    z += sh * n;
  }
  if (n > 0) {
    const kl = right((kvStart + z) / 2);
    out += pill(kl[0], kl[1], `${reservedUsedFrac != null ? 'reserved' : 'cache'}: ${fmtInt(n)} × ${fmtBytes(chatBytes)}`, { anchor: 'start', tone: 'accent', swatch: 'var(--c-kv)' });
    if (note) out += pill(kl[0], kl[1] + pillStep() + 10, note, { anchor: 'start', hero: true });
  }
  const topZ = 1 + g.bytes / GB * K;
  if (topZ - z > 0.02) {
    out += box(iso, { x: X, y: Y, z, w: W, d: D, h: topZ - z, cls: 'ghost' });
    const free = g.bytes - weightsBytes - workBytes - n * chatBytes;
    const fl = right((z + topZ) / 2);
    if (n === 0 && free > 0) out += pill(fl[0], fl[1], `room for cache ≤ ${fmtGB(free)}`, { anchor: 'start', hero: hero === 'room' });
    else if (showFree) out += pill(fl[0], fl[1] - 10, `free ${fmtGB(free)}`, { anchor: 'start', minor: true });
  }
  if (users) out += flow(iso, [[-4, 7, 0.45], [0, 5, 0.6]], { count: 3, color: 'var(--c-user)' });
  return out;
}

// The model as a stack of layer plates. 'token': each layer writes a K and a V for the new token.
// 'all': the same, counted over every layer. 'chat': every token of one chat, as two long slabs.
function layers(o) {
  const { shown = 9, total = q.layers, mode = 'token', iso = makeIso({ scale: 22, ox: 330, oy: 150 }) } = o;
  const PH = 0.32, GAP = 0.5;
  let out = box(iso, { x: -0.5, y: -0.5, z: -0.4, w: 6, d: 6, h: 0.4, color: 'var(--c-plate)', shadow: 0.6 });
  for (let k = 0; k < shown; k++) {
    const z = k * GAP;
    out += box(iso, { x: 0, y: 0, z, w: 5, d: 5, h: PH, color: 'var(--c-plate)', cls: 'thin' });
    if (mode !== 'chat') {
      out += box(iso, { x: 6.2, y: 1.2, z, w: 0.9, d: 0.9, h: PH + 0.1, color: 'var(--c-k)', cls: 'thin pop', delay: 0.15 * k });
      out += box(iso, { x: 6.2, y: 2.6, z, w: 0.9, d: 0.9, h: PH + 0.1, color: 'var(--c-v)', cls: 'thin pop', delay: 0.15 * k + 0.05 });
    }
  }
  const topZ = (shown - 1) * GAP + PH;
  const base = iso.p(5.5, 5.5, -0.4); // front corner of the base plate
  const side = iso.p(0, 5, topZ / 2); // middle of the stack's left edge
  const layersText = `${total} layers (${shown} shown)`;

  if (mode === 'token') {
    // the new token climbing the stack
    const a = iso.p(5, 2.5, -0.2), b = iso.p(5, 2.5, topZ + 0.4);
    out += `<circle class="dot" r="6" fill="var(--c-user)"><animateMotion dur="2.6s" repeatCount="indefinite" path="M${a[0].toFixed(1)},${a[1].toFixed(1)} L${b[0].toFixed(1)},${b[1].toFixed(1)}"/></circle>`;
    out += pill(a[0], base[1] + 34, 'new token', { minor: true, swatch: 'var(--c-user)' });
    const kTop = iso.p(7.1, 1.2, topZ + 0.1), vLow = iso.p(6.65, 3.5, 0.1);
    out += leader(kTop, [kTop[0] + 60, kTop[1] - 34]) + pill(kTop[0] + 60, kTop[1] - 34, 'key (K)', { anchor: 'start', swatch: 'var(--c-k)' });
    out += leader(vLow, [vLow[0] + 70, vLow[1] + 40]) + pill(vLow[0] + 70, vLow[1] + 40, 'value (V)', { anchor: 'start', swatch: 'var(--c-v)' });
    out += pill(side[0] - 20, side[1], layersText, { anchor: 'end', minor: true });
    const top = iso.p(0, 0, topZ);
    out += pill(top[0] + 40, top[1] - 40, 'one K and one V per layer', { hero: true });
  } else if (mode === 'all') {
    // a bracket over every layer's K and V
    const b0 = iso.p(7.6, 1.2, 0), b1 = iso.p(7.6, 1.2, topZ + 0.42);
    out += leader(b0, b1) + leader(b0, [b0[0] - 8, b0[1] - 4]) + leader(b1, [b1[0] - 8, b1[1] - 4]);
    out += pill((b0[0] + b1[0]) / 2 + 16, (b0[1] + b1[1]) / 2, layersText, { anchor: 'start' });
    out += pill(base[0], base[1] + 36, `${total} × ${fmtInt(s.perLayer)} B = ${fmtInt(s.perToken)} B per token`, { hero: true });
  } else {
    const L = 7, X0 = 6.2;
    out += box(iso, { x: X0, y: 1.2, z: 0, w: L, d: 0.9, h: topZ, color: 'var(--c-k)', cls: 'pop' });
    out += box(iso, { x: X0, y: 2.6, z: 0, w: L, d: 0.9, h: topZ, color: 'var(--c-v)', cls: 'pop', delay: 0.1 });
    // the tokens axis above the slabs, with ticks at half and full length
    const zA = topZ + 0.9;
    out += wire(iso, [[X0, 2.35, zA], [X0 + L, 2.35, zA]], { arrow: true });
    for (const [frac, label] of [[0.5, fmtInt(s.ctxMainHalf)], [1, fmtTokens(s.ctx.main)]]) {
      const t0 = iso.p(X0 + L * frac, 2.35, zA - 0.25), t1 = iso.p(X0 + L * frac, 2.35, zA + 0.25);
      out += leader(t0, t1) + text(t1[0] + 8, t1[1] - 4, label, { anchor: 'start', size: 14, weight: 600, cls: frac < 1 ? 'minor' : '' });
    }
    const mid = iso.p(X0 + L / 2, 2.35, zA);
    out += pill(mid[0] - 10, mid[1] - 62, `one chat: ${fmtBytes(s.chatMain)}`, { hero: true });
    const front = iso.p(X0 + L, 3.5, 0);
    out += pill(front[0], front[1] + 32, `${fmtTokens(s.ctx.main)} × ${fmtInt(s.perToken)} B`, {});
    out += pill(side[0] - 20, side[1], layersText, { anchor: 'end', minor: true });
  }
  return out;
}

// One layer, zoomed: K and V split into KV heads.
function oneLayer() {
  const iso = makeIso({ scale: 26, ox: 360, oy: 200 });
  let out = box(iso, { x: 1.5, y: 1.5, z: 0, w: 3.5, d: 3.5, h: 0.5, color: 'var(--accent)', shadow: 0.6 });
  for (let h = 0; h < q.kvHeads; h++) {
    out += box(iso, { x: 7, y: h * 0.72, z: 0, w: 1.1, d: 0.62, h: 2.2, color: 'var(--c-k)', cls: 'thin pop', delay: 0.06 * h });
    out += box(iso, { x: 8.6, y: h * 0.72, z: 0, w: 1.1, d: 0.62, h: 2.2, color: 'var(--c-v)', cls: 'thin pop', delay: 0.06 * h + 0.3 });
  }
  const kTop = iso.p(7.55, 0.31, 2.2), vSide = iso.p(9.7, 0.31, 1.1);
  out += leader(kTop, [kTop[0], kTop[1] - 34]) + pill(kTop[0], kTop[1] - 46, `K: ${q.kvHeads} heads × ${q.headDim}`, { swatch: 'var(--c-k)' });
  out += leader(vSide, [vSide[0] + 40, vSide[1] - 30]) + pill(vSide[0] + 40, vSide[1] - 30, `V: ${q.kvHeads} heads × ${q.headDim}`, { anchor: 'start', swatch: 'var(--c-v)' });
  const plate = iso.p(1.5, 5, 0.25);
  out += pill(plate[0] - 12, plate[1], 'one layer, one token', { anchor: 'end', minor: true });
  const low = iso.p(9.7, q.kvHeads * 0.72, 0);
  out += pill(low[0], low[1] + 40, `${KV} × ${q.kvHeads} × ${q.headDim} × ${b16} bytes = ${fmtInt(s.perLayer)} bytes`, { hero: true });
  return out;
}

// Two models of about the same size: per-token cache drawn as stacked KV heads.
function compare() {
  const iso = makeIso({ scale: 22, ox: 450, oy: 360 });
  const H = 11 / s.l65.kvHeads; // tower units per KV head (the 65B tower is 11 units tall)
  const draw = (x, y, m) => {
    let o = box(iso, { x, y, z: 0, w: 4, d: 4, h: 0.4, color: 'var(--c-plate)', shadow: 0.5 });
    for (let k = 0; k < m.kvHeads; k++) o += box(iso, { x: x + 0.5, y: y + 0.5, z: 0.4 + k * H, w: 3, d: 3, h: H, color: k % 2 ? 'var(--c-kv)' : 'var(--c-kv2)', cls: 'thin pop', delay: Math.min(0.02 * k, 1) });
    return o;
  };
  // both towers stand on one ground line (x + y equal), close together
  let out = draw(-5, 5, s.l65) + draw(5, -5, s.l70);
  const a = iso.p(-1, 9, 0), b = iso.p(9, -1, 0);
  for (const [p, m, per, tone] of [[a, s.l65, s.l65PerToken, 'warn'], [b, s.l70, s.l70PerToken, 'accent']]) {
    out += pill(p[0], p[1] + 28, m.name, {});
    out += pill(p[0], p[1] + 28 + pillStep(), `${m.kvHeads} KV heads`, {});
    out += pill(p[0], p[1] + 28 + 2 * pillStep(), `${fmtBytes(per)} per token`, { tone });
  }
  const mid = iso.p(5, -5, 0.4 + s.l70.kvHeads * H);
  out += pill(mid[0] - 130, mid[1] - 60, `${s.ratio6570}× more cache per token`, { hero: true });
  return out;
}

// gpt-oss-120b: layers alternate. Full layers keep every token (long shelf), window layers keep
// only the last few (short shelf). Both point the same way, so the lengths compare directly.
function windowLayers() {
  const iso = makeIso({ scale: 21, ox: 300, oy: 170 });
  const shown = 12, GAP = 0.85, PH = 0.3;
  const Lfull = 9, Lwin = Math.max(Lfull * s.oss.window / s.ossCtx, 0.8); // to scale they would be too thin to see
  let out = box(iso, { x: -0.5, y: -0.5, z: -0.4, w: 6, d: 6, h: 0.4, color: 'var(--c-plate)', shadow: 0.6 });
  for (let k = 0; k < shown; k++) {
    const z = k * GAP, win = k % 2 === 0; // config: layer_types alternates, starting with sliding_attention
    out += box(iso, { x: 0, y: 0, z, w: 5, d: 5, h: PH, color: 'var(--c-plate)', cls: 'thin' });
    out += box(iso, { x: 5.2, y: 1.5, z, w: win ? Lwin : Lfull, d: 2, h: PH, color: win ? 'var(--c-window)' : 'var(--c-full)', cls: 'thin pop', delay: 0.06 * k });
  }
  const topZ = (shown - 1) * GAP + PH;
  const fEnd = iso.p(5.2 + Lfull, 3.5, topZ);
  out += pill(fEnd[0] + 12, fEnd[1] - 24, `full layers: all ${fmtInt(s.ossCtx)} tokens`, { anchor: 'start', swatch: 'var(--c-full)' });
  const wEnd = iso.p(5.2 + Lwin, 3.5, 0.15);
  out += leader(wEnd, [wEnd[0] + 30, wEnd[1] + 64]) + pill(wEnd[0] + 30, wEnd[1] + 64, `window layers: last ${s.oss.window} tokens`, { anchor: 'start', hero: true, swatch: 'var(--c-window)' });
  out += text(wEnd[0] + 40, wEnd[1] + 64 + pillStep() + 4, 'drawn longer than scale', { size: 14, cls: 'muted' });
  const l = iso.p(0, 5, topZ / 2);
  out += pill(l[0] - 16, l[1], `${s.oss.layers} layers (${shown} shown)`, { anchor: 'end', minor: true });
  return out;
}

// What the model fixes and what the server can change.
function lockCard() {
  const W = 420, H = 150;
  const t = (x, y, str, o = {}) => text(x, y, str, { size: o.size || 14, weight: o.weight || 400, cls: o.cls || '' });
  let out = `<g class="pop"><rect class="card-bg" x="240" y="120" width="${W}" height="${H}" rx="12"/>`;
  out += t(256, 148, 'Set by the model', { weight: 700 }) + t(256, 172, `layers ${q.layers}, KV heads ${q.kvHeads}`) + t(256, 194, `head size ${q.headDim}`);
  out += t(460, 148, 'Set by the server', { weight: 700 }) + t(460, 172, 'bytes per number') + t(460, 194, 'chat length') + t(460, 216, 'chats at once');
  out += '</g>';
  out += pill(450, 96, 'fixed at training', { hero: true });
  return asCard({
    kind: 'table', title: 'What the model fixes, and what the server can change', hero: 'fixed at training',
    cols: [['Set by the model'], ['Set by the server']],
    rows: [[`layers: ${q.layers}`, 'bytes per number'], [`KV heads: ${q.kvHeads}`, 'chat length'], [`head size: ${q.headDim}`, 'chats at once']],
  }, out);
}

// A small 2D card: chats that fit at each context length.
function fitCard(x0 = 16, y0 = 0) {
  const rows = [[s.ctx.short, s.fitShort], [s.ctx.main, s.fitMain], [s.ctx.long, s.fitLong], [s.ctx.longer, s.fitLonger], [s.ctx.max, s.fitMax]];
  const W = 400, H = 42 + rows.length * 30, max = rows[0][1], barX = x0 + 14 + 108 * labelScaleNow(); // the bars start after the labels, however big those are
  let out = `<g class="pop minor"><rect class="card-bg" x="${x0}" y="${y0}" width="${W}" height="${H}" rx="12"/>`;
  out += text(x0 + 14, y0 + 26, `Chats that fit · ${q.name} · ${gpu.name}`, { size: 14, weight: 700 });
  rows.forEach(([ctx, n], k) => {
    const y = y0 + 42 + k * 30, bw = Math.max(3, (W - 200) * n / max);
    out += text(x0 + 14, y + 15, `${fmtInt(ctx)} tok`, { size: 14, cls: 'muted' });
    out += `<rect class="bar" x="${barX}" y="${y + 3}" width="${bw.toFixed(1)}" height="17" rx="3" fill="var(--c-kv)"/>`;
    out += text(barX + 6 + bw, y + 16, `${n}`, { size: 14, weight: 700 });
  });
  return out + '</g>';
}

// ---------- steps -----------------------------------------------------------

const T = (n) => fmtTokens(n);
const metric = (v, tone, sub) => ({ v, tone, sub });

const steps = [
  {
    short: 'Fewer users', chapter: 'problem',
    title: 'Long prompts, fewer users',
    body: [
      `<p>A support bot runs <b>${q.name}</b> on one <b>${gpu.name}</b>. With short questions, about ${T(s.ctx.short)} per chat, up to <b>${s.fitShort}</b> chats fit in memory at once.</p>`,
      `<p>Then customers start pasting long documents. Each chat grows to ${T(s.ctx.long)}. Now only <b>${s.fitLong}</b> chats fit. Everyone else waits.</p>`,
      `<p>Same GPU. Same model. What ran out?</p>`,
    ],
    callout: { kind: 'warn', text: `The weights didn't grow. Something else grows with every token of every chat.` },
    changes: [['~', `Tokens per chat: ${fmtInt(s.ctx.short)} → ${fmtInt(s.ctx.long)}`], ['~', `Chats that fit: ${s.fitShort} → ${s.fitLong}`], ['+', 'A line of waiting users']],
    metrics: { context: metric(T(s.ctx.long)), fit: metric(`${s.fitLong}`, 'bad', `was ${s.fitShort}`) },
    scene: () => tower({ chats: s.fitLong, chatBytes: s.chatLong, waiting: true, hero: 'chats', showFree: true }),
  },
  {
    short: 'The cache', chapter: 'technique',
    title: 'What the cache keeps',
    body: [
      `<p>To write each new token, a standard attention layer looks back at every earlier token (lesson 2.9).</p>`,
      `<p>So for every token it has seen, every such layer keeps a <b>key (K)</b> and a <b>value (V)</b> (two lists of numbers made for that token: later tokens match against the key and read out the value), one pair for each of its KV heads (the next step counts them). Keeping them saves recomputing the whole past for every new token.</p>`,
      `<p>This store is the <b>KV cache</b>. It sits in GPU memory next to the weights.</p>`,
    ],
    callout: { kind: 'insight', text: `The weights are shared by every chat. The cache belongs to one chat, and it grows with every token.` },
    changes: [['+', 'A K and a V in every layer, for every token']],
    metrics: { context: metric('one token') },
    scene: () => layers({ mode: 'token' }),
  },
  {
    short: 'One layer', chapter: 'technique',
    title: 'One token, one layer',
    body: [
      `<p>${q.name}'s config file says it has <b>${q.kvHeads} KV heads</b> (<code>num_key_value_heads</code>), each <b>${q.headDim}</b> numbers long (<code>head_dim</code>; when a config has no head_dim, it is hidden size ÷ attention heads).</p>`,
      `<p>One token in one layer stores K and V: ${KV} × ${q.kvHeads} × ${q.headDim} numbers. By default the engine keeps them in the model's own number format, BF16 for ${q.name}: ${b16} bytes per number.</p>`,
      `<p>${KV} × ${q.kvHeads} × ${q.headDim} × ${b16} = <b>${fmtInt(s.perLayer)} bytes</b>. So one layer's K holds KV heads × head size numbers for every token of every chat, and V the same.</p>`,
    ],
    callout: { kind: 'tip', text: `Count KV heads, not attention heads. ${q.name} has ${q.attnHeads} query heads but only ${q.kvHeads} KV heads: each group of query heads shares one K and V. This is grouped-query attention, GQA (lesson 2.13).` },
    changes: [['+', `${fmtInt(s.perLayer)} bytes per token, per layer`]],
    metrics: { context: metric('one token'), perToken: metric(`${fmtInt(s.perLayer)} B`, '', 'one layer') },
    scene: oneLayer,
  },
  {
    short: 'All layers', chapter: 'technique',
    title: 'Every layer keeps its own',
    body: [
      `<p>Each layer has its own K and V. ${q.name} has <b>${q.layers} layers</b> (<code>num_hidden_layers</code>).</p>`,
      `<p>${fmtInt(s.perLayer)} × ${q.layers} = <b>${fmtInt(s.perToken)} bytes</b> (${fmtKB(s.perToken)}) for a single token. A chat has thousands.</p>`,
      `<p>The whole rule: bytes per token = ${KV} (K and V) × KV heads × head size × bytes per number × layers. Layers, KV heads and head size come from the config file. Bytes per number follows the model's own format unless you change the engine's cache type (the FP8 step shows how).</p>`,
    ],
    callout: { kind: 'warn', text: `This rule fits models where every layer keeps its own K and V for each KV head (MHA and GQA). Some designs count differently: MLA (DeepSeek-V3) caches one small compressed vector plus a small position key instead, some models share one K and V across several layers, and Mamba layers keep a fixed-size state.` },
    changes: [['~', `${fmtInt(s.perLayer)} → ${fmtInt(s.perToken)} bytes per token`]],
    metrics: { context: metric('one token'), perToken: metric(`${fmtInt(s.perToken)} B`) },
    scene: () => layers({ mode: 'all' }),
  },
  {
    short: 'One chat', chapter: 'technique',
    title: 'Every token of a chat',
    body: [
      `<p>A chat of ${T(s.ctx.main)} (the prompt plus the answer so far) keeps all of them.</p>`,
      `<p>${fmtInt(s.perToken)} × ${fmtInt(s.ctx.main)} = <b>${fmtBytes(s.chatMain)}</b> for one chat.</p>`,
      `<p>Twice the tokens, twice the memory. The cache grows in a straight line with the chat.</p>`,
      `<p>And every new token reads this whole cache: ${fmtBytes(s.chatMain)} at the ${gpu.name}'s peak ${gpu.bandwidthTBs} TB/s takes at least ${s.readMs.toFixed(2)} ms, just to read. Lesson 5.2 shows why that makes writing tokens slow.</p>`,
    ],
    callout: { kind: 'tip', text: `Context means everything the model has seen in this chat: system prompt, history, pasted documents and its own answer so far.` },
    changes: [['+', `${fmtBytes(s.chatMain)} for one ${fmtInt(s.ctx.main)}-token chat`]],
    metrics: { context: metric(T(s.ctx.main)), perToken: metric(`${fmtInt(s.perToken)} B`), perChat: metric(fmtBytes(s.chatMain)) },
    scene: () => layers({ mode: 'chat' }),
  },
  {
    short: 'Budget', chapter: 'solution',
    title: 'The memory budget',
    body: [
      `<p>The card is sold as <b>${gpu.name}</b>. <code>nvidia-smi</code> shows <b>${fmtInt(gpu.smiMiB)} MiB</b> on it, which is <b>${fmtGB(gpu.bytes)}</b> in this lesson's units (a GB here is 10<sup>9</sup> bytes).</p>`,
      `<p>${q.name}'s weights take <b>${fmtGB(q.weightBytes)}</b>, the total in its safetensors index (safetensors is the file format the weights ship in). That leaves at most <b>${fmtGB(s.budget)}</b> for the cache.</p>`,
      `<p>"At most", because the engine needs working memory too: activations (the numbers each layer hands to the next) and CUDA graphs (GPU work recorded once, then replayed). vLLM ${VLLM_EXTENSIBLE_SINCE} and later measures what is free after warm-up and gives it to the cache; <code>--gpu-memory-utilization</code> caps its share (default ${VLLM_UTIL.extensible} when the extensible KV cache is on, ${VLLM_UTIL.other} otherwise; vLLM docs, ${CHECKED}). Lesson 5.18 starts a real engine and reads its numbers.</p>`,
    ],
    callout: { kind: 'warn', text: `Units trap. MiB and GiB count in powers of two (2<sup>20</sup> and 2<sup>30</sup> bytes); this lesson's GB is 10<sup>9</sup> bytes. The "${gpu.soldAsGB}GB" in the card's name is nearer ${gpu.soldAsGB} GiB: nvidia-smi's figure is ${fmtGiB(gpu.bytes)}. Mixing the units moves results by ${Math.round(UNIT_GAP.mib)} to ${Math.round(UNIT_GAP.gib)}%.` },
    changes: [['+', `GPU memory: ${fmtGB(gpu.bytes)}`], ['+', `Weights: ${fmtGB(q.weightBytes)}`], ['+', `Room for the cache: at most ${fmtGB(s.budget)}`]],
    metrics: { context: metric(T(s.ctx.main)), perToken: metric(`${fmtInt(s.perToken)} B`), perChat: metric(fmtBytes(s.chatMain)), budget: metric(`≤ ${fmtGB(s.budget)}`) },
    scene: () => tower({ chats: 0, chatBytes: s.chatMain, users: false, hero: 'room' }),
  },
  {
    short: 'Fit', chapter: 'insight',
    title: 'How many chats fit',
    body: [
      `<p>${fmtGB(s.budget)} ÷ ${fmtBytes(s.chatMain)} per chat = <b>${s.fitMain} chats</b> of ${T(s.ctx.main)}.</p>`,
      `<p>That's the ceiling. Working memory and wasted space make the real number lower.</p>`,
      `<p>Chat number ${s.fitMain + 1} has to wait, or someone gets paused (lesson 5.13).</p>`,
    ],
    callout: { kind: 'insight', text: `Counted in tokens, the whole cache holds ${fmtInt(s.tokensInBudget)} tokens. Every chat draws from that one pool.` },
    changes: [['+', `${s.fitMain} chats of ${fmtInt(s.ctx.main)} tokens fit`]],
    metrics: { context: metric(T(s.ctx.main)), perToken: metric(`${fmtInt(s.perToken)} B`), perChat: metric(fmtBytes(s.chatMain)), budget: metric(`≤ ${fmtGB(s.budget)}`), fit: metric(`${s.fitMain}`, 'good') },
    scene: () => tower({ chats: s.fitMain, chatBytes: s.chatMain, hero: 'chats', showFree: true }),
  },
  {
    short: 'Long or many', chapter: 'tradeoff',
    title: 'Long chats or many chats',
    body: [
      `<p>The pool is fixed, so context length and users trade against each other.</p>`,
      `<p>${T(s.ctx.short)}: <b>${s.fitShort}</b> chats. ${T(s.ctx.main)}: <b>${s.fitMain}</b>. ${T(s.ctx.longer)}: <b>${s.fitLonger}</b>. ${T(s.ctx.max)} (${q.name}'s limit): <b>${s.fitMax}</b>.</p>`,
      `<p>Try any length in the calculator below the lesson.</p>`,
    ],
    callout: { kind: 'tip', text: `Going from ${fmtInt(s.ctx.short)}-token to ${fmtInt(s.ctx.longer)}-token chats cuts the chats one GPU can hold from ${s.fitShort} to ${s.fitLonger}, before compute is even a question.` },
    changes: [['~', `${fmtInt(s.ctx.longer)} tokens per chat`], ['~', `Chats that fit: ${s.fitLonger}`]],
    metrics: { context: metric(T(s.ctx.longer)), perToken: metric(`${fmtInt(s.perToken)} B`), perChat: metric(fmtBytes(s.chatLonger)), budget: metric(`≤ ${fmtGB(s.budget)}`), fit: metric(`${s.fitLonger}`, 'bad') },
    scene: () => tower({ chats: s.fitLonger, chatBytes: s.chatLonger, waiting: true, hero: 'chats', iso: makeIso({ scale: 20, ox: 470, oy: 300 }) }) + fitCard(),
  },
  {
    short: '65B vs 70B', chapter: 'case',
    title: `Case: about the same size, ${s.ratio6570}× the cache`,
    body: [
      `<p><b>${s.l65.name}</b> gave every query head its own K and V: <b>${s.l65.kvHeads} KV heads</b>. <b>${s.l70.name}</b>, about the same size, kept the same ${s.l70.layers} layers and head size but shared each K and V across a group of query heads: <b>${s.l70.kvHeads} KV heads</b>.</p>`,
      `<p>Per token: ${fmtBytes(s.l65PerToken)} against ${fmtBytes(s.l70PerToken)}. One ${fmtInt(s.caseCtx)}-token chat (${s.l65.name}'s full context): ${fmtGB(s.l65Chat)} against ${fmtGB(s.l70Chat)}.</p>`,
      `<p>${s.ratio6570}× less cache per token, so about ${s.ratio6570}× more chats fit in the same memory.</p>`,
    ],
    callout: { kind: 'tip', text: `The Llama 2 paper says its 34B and 70B models use grouped-query attention "for improved inference scalability". All five current models in this lesson's calculator use it too (see their configs).` },
    changes: [['-', `${s.l65.kvHeads} → ${s.l70.kvHeads} KV heads`], ['~', `${fmtBytes(s.l65PerToken)} → ${fmtBytes(s.l70PerToken)} per token`]],
    metrics: { context: metric(T(s.caseCtx)), perToken: metric(fmtBytes(s.l70PerToken), 'good', `was ${fmtBytes(s.l65PerToken)}`), perChat: metric(fmtGB(s.l70Chat), 'good', `was ${fmtGB(s.l65Chat)}`) },
    scene: compare,
  },
  {
    short: 'Locked in', chapter: 'insight',
    title: 'Set when the model is made',
    body: [
      `<p>Look at the formula again. Layers, KV heads and head size are fixed when the model is designed and trained. No server setting changes them.</p>`,
      `<p>The server can change the cache type (bytes per number), the context limit, how many chats run and how much memory the cache gets. It cannot change layers, KV heads or head size.</p>`,
      `<p>So the biggest cache savings are decided before training, by choosing fewer KV heads. Changing a trained model means training it more: the GQA paper reports turning a multi-head model into one with a single KV head using ${GQA_UPTRAIN_PCT}% of the original pre-training compute (lesson 2.13).</p>`,
    ],
    callout: { kind: 'insight', text: `Going from ${LOCKIN.from} to ${LOCKIN.to} KV heads makes the cache ${s.lockRatio}× smaller, because it scales with the number of KV heads. For ${q.name}'s other numbers, that is ${s.fitMain} chats of ${T(s.ctx.main)} instead of ${s.lockFit}.` },
    changes: [['~', `KV heads ${LOCKIN.from} → ${LOCKIN.to}: ${s.lockRatio}× smaller cache`]],
    metrics: { context: metric(T(s.ctx.main)), perToken: metric(`${fmtInt(s.perToken)} B`), fit: metric(`${s.fitMain}`, 'good', `${s.lockFit} with ${LOCKIN.from} KV heads`) },
    scene: lockCard,
  },
  {
    short: 'Windows', chapter: 'case',
    title: 'Case: layers that only remember a window',
    body: [
      `<p><b>${s.oss.name}</b> mixes two kinds of layer (its config's <code>layer_types</code>): ${s.oss.slidingLayers} layers keep only the last <b>${s.oss.window} tokens</b>, and ${s.ossFullLayers} keep everything.</p>`,
      `<p>At ${T(s.ossCtx)}: the full layers hold ${fmtBytes(s.ossChat - s.ossSlidingPart)}, the window layers just ${fmtBytes(s.ossSlidingPart)}. Total <b>${fmtBytes(s.ossChat)}</b>, instead of ${fmtBytes(s.ossChatAllFull)} if every layer kept everything.</p>`,
      `<p>This saving needs an engine that frees a token's K and V once it leaves the window. vLLM's hybrid KV cache manager does; check yours before counting on it.</p>`,
    ],
    callout: { kind: 'insight', text: `Only the full layers keep growing, so the longer the chat, the closer the cache gets to ${s.ossFullPct}% of an all-full model. At ${fmtInt(s.ossLong)} tokens: ${fmtGB(s.ossLongChat)} instead of ${fmtGB(s.ossLongAllFull)}.` },
    changes: [['+', `${s.oss.slidingLayers} window layers capped at ${s.oss.window} tokens`], ['~', `${fmtBytes(s.ossChatAllFull)} → ${fmtBytes(s.ossChat)} per chat`]],
    metrics: { context: metric(T(s.ossCtx)), perToken: metric('varies', '', 'with length'), perChat: metric(fmtBytes(s.ossChat), 'good', `not ${fmtBytes(s.ossChatAllFull)}`) },
    scene: windowLayers,
  },
  {
    short: 'FP8 cache', chapter: 'solution',
    title: 'Fewer bytes per number',
    body: [
      `<p>Store K and V in FP8 (${b8} byte per number) instead of BF16 (${b16} bytes), and every number above halves: <b>${fmtInt(s.fp8PerToken)} bytes</b> per token.</p>`,
      `<p>At ${T(s.ctx.main)}: <b>${s.fp8FitMain}</b> chats instead of ${s.fitMain}${s.fp8Doubles ? '' : ' (not exactly twice: both counts round down to whole chats)'}.</p>`,
      `<p>In vLLM it is one setting, <code>--kv-cache-dtype fp8</code>, if your engine and GPU support it.</p>`,
    ],
    callout: { kind: 'warn', text: `Fewer bits can cost quality. Lesson 5.35 shows how to measure it on your own traffic before you switch.` },
    changes: [['~', `${fmtInt(s.perToken)} → ${fmtInt(s.fp8PerToken)} bytes per token`], ['~', `Chats that fit: ${s.fitMain} → ${s.fp8FitMain}`]],
    metrics: { context: metric(T(s.ctx.main)), perToken: metric(`${fmtInt(s.fp8PerToken)} B`, '', 'FP8'), perChat: metric(fmtBytes(s.fp8ChatMain)), budget: metric(`≤ ${fmtGB(s.budget)}`), fit: metric(`${s.fp8FitMain}`, 'good') },
    scene: () => tower({ chats: s.fp8FitMain, chatBytes: s.fp8ChatMain, hero: 'chats' }),
  },
  {
    short: 'Reserved', chapter: 'tradeoff',
    title: 'Reserved but empty',
    body: [
      `<p>So far every chat was exactly ${T(s.ctx.main)} long. Real chats vary, and a server can't know in advance how long an answer will run.</p>`,
      `<p>Earlier serving systems such as FasterTransformer and Orca reserved room for each request's maximum length (the PagedAttention paper). Reserve ${q.name}'s config maximum, ${T(s.ctx.max)}, and only <b>${s.fitMax}</b> chats fit. If every chat then used ${T(s.ctx.main)}, <b>${s.reservedEmptyPct}%</b> of the reserved memory would sit empty.</p>`,
      `<p>Lesson 5.8 shows how engines hand out memory in small blocks instead, only as a chat grows.</p>`,
    ],
    callout: { kind: 'next', text: `Next lesson: PagedAttention, or how to stop reserving memory nobody uses.` },
    changes: [['~', `Reserve ${fmtInt(s.ctx.max)} tokens per chat`], ['-', `Chats that fit: ${s.fitMain} → ${s.fitMax}`]],
    metrics: { context: metric(`${fmtInt(s.ctx.main)} used`, '', `of ${fmtInt(s.ctx.max)} reserved`), perToken: metric(`${fmtInt(s.perToken)} B`), perChat: metric(fmtBytes(s.chatMax), '', 'reserved'), budget: metric(`≤ ${fmtGB(s.budget)}`), fit: metric(`${s.fitMax}`, 'bad') },
    scene: () => tower({ chats: s.fitMax, chatBytes: s.chatMax, waiting: true, reservedUsedFrac: s.ctx.main / s.ctx.max, note: `used ${s.reservedUsedPct}% · empty ${s.reservedEmptyPct}%` }),
  },
  {
    short: 'Recap', chapter: 'recap',
    title: 'Recap',
    body: [
      `<ul class="takeaways">
        <li>Cache per token = ${KV} (K and V) × KV heads × head size × bytes per number × layers, for MHA and GQA models. Three come from the config file; bytes per number is an engine setting.</li>
        <li>${q.name}: ${fmtInt(s.perToken)} bytes per token, ${fmtBytes(s.chatMain)} per ${fmtInt(s.ctx.main)}-token chat.</li>
        <li>Room for the cache = GPU memory − weights − working memory. Take GPU memory from nvidia-smi and convert MiB to bytes. Chats that fit = room ÷ one chat.</li>
        <li>Longer chats mean fewer users: ${s.fitShort} at ${fmtInt(s.ctx.short)} tokens, ${s.fitLonger} at ${fmtInt(s.ctx.longer)} on one ${gpu.name}.</li>
        <li>Fewer KV heads (GQA), window layers and an FP8 cache all shrink it.</li>
      </ul>`,
    ],
    callout: { kind: 'next', text: `Next: 5.8 PagedAttention. Then 5.35 measures what an FP8 cache costs in quality.` },
    changes: [],
    metrics: { context: metric(T(s.ctx.main)), perToken: metric(`${fmtInt(s.perToken)} B`), perChat: metric(fmtBytes(s.chatMain)), budget: metric(`≤ ${fmtGB(s.budget)}`), fit: metric(`${s.fitMain}`, 'good') },
    scene: () => tower({ chats: s.fitMain, chatBytes: s.chatMain, hero: 'chats' }),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  const models = ['qwen3-8b', 'llama31-8b', 'mistral-7b', 'gpt-oss-120b', 'llama31-70b'];
  el.innerHTML = `
    <h2>Try it: your own model and GPU</h2>
    <p class="lead">Change anything. Every number is computed with the same formula as the lesson.</p>
    <div class="calc">
      <div>
        <label for="c-model">Model</label>
        <select id="c-model">${models.map((k) => `<option value="${k}">${MODELS[k].name}</option>`).join('')}</select>
        <label for="c-ctx">Tokens per chat: <span class="val" id="c-ctx-v"></span></label>
        <input type="range" id="c-ctx" min="256" max="40960" step="256" value="${s.ctx.main}" />
        <fieldset><legend>Cache numbers</legend>
          <div class="radio-row">${Object.entries(KV_DTYPES).map(([k, d]) => `<label><input type="radio" name="c-dt" value="${k}" ${k === 'bf16' ? 'checked' : ''}/>${d.name} (${d.bytes} B)</label>`).join('')}</div></fieldset>
        <fieldset><legend>GPU</legend>
          <div class="radio-row">${Object.entries(GPUS).map(([k, g]) => `<label><input type="radio" name="c-gpu" value="${k}" ${k === 'h100-sxm' ? 'checked' : ''}/>${g.name}</label>`).join('')}</div></fieldset>
        <label for="c-work">Engine working memory (your assumption): <span class="val" id="c-work-v"></span></label>
        <input type="range" id="c-work" min="0" max="12" step="0.5" value="0" />
        <div class="out" id="c-out" aria-live="polite"></div>
        <div class="note" id="c-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="c-svg" class="stage" role="img" aria-label="GPU memory for the chosen settings"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const m = MODELS[$('c-model').value];
    const ctxIn = $('c-ctx');
    ctxIn.max = String(Math.max(256, Math.floor(m.maxContext / 256) * 256));
    if (+ctxIn.value > +ctxIn.max) ctxIn.value = ctxIn.max;
    const ctx = +ctxIn.value;
    const dt = KV_DTYPES[el.querySelector('input[name="c-dt"]:checked').value];
    const g = GPUS[el.querySelector('input[name="c-gpu"]:checked').value];
    const work = +$('c-work').value * GB;
    $('c-ctx-v').textContent = `${fmtInt(ctx)} (model max ${fmtInt(m.maxContext)})`;
    $('c-work-v').textContent = fmtGB(work, 1);
    const perChat = kvBytesForSequence(m, ctx, dt.bytes);
    const room = g.bytes - m.weightBytes; // before working memory
    const budget = kvBudget(g.bytes, m.weightBytes, work);
    const n = chatsThatFit(budget, perChat);
    const perTok = m.window ? 'varies' : `${fmtInt(bytesPerTokenLayer(m, dt.bytes) * m.layers)} B`;
    $('c-out').innerHTML = [
      ['Cache per token', perTok], ['Cache per chat', fmtBytes(perChat)],
      ['Room for the cache', budget > 0 ? fmtGB(budget) : 'none'], ['Chats that fit', fmtInt(n)],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    const note = $('c-note');
    note.className = 'note bad';
    if (room <= 0) {
      note.textContent = `The weights alone (${fmtGB(m.weightBytes)}) don't fit in the ${g.name}'s ${fmtGB(g.bytes)}. Split the model over several GPUs (lesson 5.38) or store it in fewer bits (lesson 5.34).`;
    } else if (budget <= 0) {
      note.textContent = `The weights fit, but ${fmtGB(work, 1)} of working memory leaves no room for the cache. Lower the working memory.`;
    } else if (n === 0) {
      note.textContent = `Not even one chat of ${fmtTokens(ctx)} fits: it needs ${fmtBytes(perChat)}, and the room is ${fmtGB(budget)}.`;
    } else {
      note.className = 'note';
      note.textContent = `${m.name}: ${m.layers} layers, ${m.kvHeads} KV heads of ${m.headDim}${m.window ? `. ${m.slidingLayers} of its layers keep only the last ${fmtInt(m.window)} tokens (counted as exactly the window; vLLM keeps a little more, since it frees whole blocks), so the cache per token depends on the length` : ''}. Weights ${fmtGB(m.weightBytes)}. ${g.name}: ${fmtGB(g.bytes)} (nvidia-smi: ${fmtInt(g.smiMiB)} MiB).`;
    }
    paint($('c-svg'), () => tower({
      chats: budget > 0 ? n : 0, chatBytes: perChat, weightsBytes: m.weightBytes, workBytes: room > 0 ? work : 0,
      g, users: false, iso: makeIso({ scale: 20, ox: 330, oy: 300 }),
    }));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'kv-cache',
  number: '5.7',
  track: 'Track 5: Inference engineering',
  section: 'B. The KV cache',
  title: 'Sizing the KV cache',
  summary: `How many bytes one token costs in the KV cache, and how many chats fit on one GPU.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate',
  nextLesson: '5.8 PagedAttention',
  nextHref: '#/5.8/1',
  metrics: [
    { key: 'context', label: 'Tokens per chat' },
    { key: 'perToken', label: 'Cache per token' },
    { key: 'perChat', label: 'Cache per chat' },
    { key: 'budget', label: 'Room for cache' },
    { key: 'fit', label: 'Chats that fit' },
  ],
  legend: [
    { label: 'weights', color: 'var(--c-weights)' },
    { label: 'KV cache (one slab = one chat)', color: 'var(--c-kv)' },
    { label: 'K', color: 'var(--c-k)' },
    { label: 'V', color: 'var(--c-v)' },
    { label: 'user / chat', color: 'var(--c-user)' },
    { label: 'waiting', color: 'var(--c-wait)' },
    { label: 'full layer', color: 'var(--c-full)' },
    { label: 'window layer', color: 'var(--c-window)' },
  ],
  goals: [
    { text: 'What the KV cache stores', step: 2 },
    { text: 'Bytes per token from a config file', step: 4 },
    { text: 'How many chats fit on one GPU', step: 7 },
    { text: 'Why long chats cost users', step: 8 },
    { text: 'Three ways to make it smaller', step: 12 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_cache.py', import.meta.url), "This prints the lesson's numbers. Edit the model's numbers or the GPU, then run it again."),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/kv-cache/math.js'),
  },
};
