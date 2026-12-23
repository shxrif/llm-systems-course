// A tiny isometric drawing kit. Everything returns SVG markup strings.
// World units: x to the right-down, y to the left-down, z up. The caller orders shapes back to front.

const COS = Math.cos(Math.PI / 6);
const SIN = Math.sin(Math.PI / 6);
const r1 = (n) => Math.round(n * 10) / 10;

// Labels are sized for the drawing. The player raises this on narrow screens so they stay readable.
let labelScale = 1;
export const setLabelScale = (v) => { labelScale = v; };
export const labelScaleNow = () => labelScale;
// Vertical room one regular pill takes, for stacking labels.
export const pillStep = () => 14 * labelScale + 20;

export function makeIso({ scale = 22, ox = 450, oy = 120 } = {}) {
  const p = (x, y, z = 0) => [ox + (x - y) * COS * scale, oy + (x + y) * SIN * scale - z * scale];
  const pts = (list) => list.map(([x, y, z]) => p(x, y, z).map(r1).join(',')).join(' ');
  return { p, pts, scale };
}

// A box with its three visible faces: top, left-front (y = y+d) and right-front (x = x+w).
// opts: x, y, z, w, d, h, color (CSS colour or var()), cls ('thin', 'ghost', 'hatch', 'reserved', 'pop'), shadow
export function box(iso, o) {
  const { x, y, z = 0, w, d, h } = o;
  const x1 = x + w, y1 = y + d, z1 = z + h;
  const top = iso.pts([[x, y, z1], [x1, y, z1], [x1, y1, z1], [x, y1, z1]]);
  const left = iso.pts([[x, y1, z], [x1, y1, z], [x1, y1, z1], [x, y1, z1]]);
  const right = iso.pts([[x1, y, z], [x1, y1, z], [x1, y1, z1], [x1, y, z1]]);
  const sh = o.shadow ? shadow(iso, x, y, z, w, d, o.shadow) : '';
  const style = o.color ? ` style="--c:${o.color}${o.delay != null ? `;animation-delay:${o.delay}s` : ''}"` : (o.delay != null ? ` style="animation-delay:${o.delay}s"` : '');
  return `${sh}<g class="box ${o.cls || ''}"${style}>` +
    `<polygon class="f-left" points="${left}"/><polygon class="f-right" points="${right}"/><polygon class="f-top" points="${top}"/></g>`;
}

// A flat footprint shadow, pushed toward the viewer.
export function shadow(iso, x, y, z, w, d, off = 0.45) {
  return `<polygon class="shadow" points="${iso.pts([[x + off, y + off, z], [x + w + off, y + off, z], [x + w + off, y + d + off, z], [x + off, y + d + off, z]])}"/>`;
}

// A rounded label pill at a screen position (already projected). anchor: 'middle' | 'start' | 'end'.
// hero: the one label a step is about (bigger, filled). minor: hidden on phones.
// swatch: a colour dot that ties the label to a colour in the drawing.
export function pill(sx, sy, text, { tone = '', anchor = 'middle', hero = false, minor = false, swatch = '', maxX = 900 } = {}) {
  const size = (hero ? 16 : 14) * labelScale;
  const r = swatch ? size * 0.32 : 0;
  const pad = swatch ? 2 * r + 8 : 0;
  const w = Math.round(text.length * size * 0.62 + 20 + pad);
  const h = size + 12;
  let left = anchor === 'middle' ? sx - w / 2 : anchor === 'end' ? sx - w : sx;
  left = Math.max(4, Math.min(left, maxX - w - 4)); // never run off the frame
  const cls = ['label', tone && `tone-${tone}`, hero && 'hero', minor && 'minor'].filter(Boolean).join(' ');
  return `<g class="${cls}"><rect x="${r1(left)}" y="${r1(sy - h / 2)}" width="${w}" height="${r1(h)}" rx="${r1(h / 2)}"/>` +
    (swatch ? `<circle class="swatch" cx="${r1(left + 10 + r)}" cy="${r1(sy)}" r="${r1(r)}" fill="${swatch}"/>` : '') +
    `<text x="${r1(left + pad + (w - pad) / 2)}" y="${r1(sy + size * 0.36)}" text-anchor="middle" font-size="${r1(size)}">${esc(text)}</text></g>`;
}

// Plain text at a screen position.
export function text(sx, sy, str, { size: baseSize = 12, anchor = 'start', cls = '', weight = 400 } = {}) {
  const size = baseSize * labelScale;
  return `<text x="${r1(sx)}" y="${r1(sy)}" font-size="${r1(size)}" font-weight="${weight}" text-anchor="${anchor}" class="${cls}">${esc(str)}</text>`;
}

// A thin line from a label to the thing it names (screen points).
export function leader(a, b) {
  return `<line class="leader" x1="${r1(a[0])}" y1="${r1(a[1])}" x2="${r1(b[0])}" y2="${r1(b[1])}"/>`;
}

// A line through world points, with an optional arrow head.
export function wire(iso, points, { arrow = true, dashed = false } = {}) {
  const d = 'M' + points.map(([x, y, z = 0]) => iso.p(x, y, z).map(r1).join(',')).join(' L');
  return `<path class="wire ${dashed ? 'dashed' : ''}" d="${d}"${arrow ? ' marker-end="url(#arrow)"' : ''}/>`;
}

// Dots flowing along world points (animated). count dots spaced over dur seconds. The negative
// begin times start every dot already on its path, so none waits at the corner (0,0).
export function flow(iso, points, { color = 'var(--c-user)', dur = 2.4, count = 3, r = 4.5 } = {}) {
  const d = 'M' + points.map(([x, y, z = 0]) => iso.p(x, y, z).map(r1).join(',')).join(' L');
  let out = '';
  for (let i = 0; i < count; i++) {
    out += `<circle class="dot" r="${r}" fill="${color}"><animateMotion dur="${dur}s" begin="${-r1((i * dur) / count)}s" repeatCount="indefinite" path="${d}"/></circle>`;
  }
  return out;
}

// Shared <defs>: arrow head and hatch pattern. Drawn once, in the main stage; other diagrams on the page use them.
export function defs() {
  return `<defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/></marker>
    <pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="7" height="7" fill="var(--c-work)"/><line x1="0" y1="0" x2="0" y2="7" stroke="var(--line)" stroke-width="1.2" opacity="0.45"/></pattern>
  </defs>`;
}

// A faint isometric grid. It is drawn larger than the frame because the stage may zoom and pan.
export function grid(width = 900, height = 560, step = 26) {
  const x0 = -width, x1 = width * 2, y0 = -height, y1 = height * 2;
  let g = '<g aria-hidden="true">';
  const slope = Math.tan(Math.PI / 6), span = y1 - y0;
  for (let c = x0 - span; c < x1 + span; c += step * 2) {
    g += `<line class="gridline" x1="${c}" y1="${y0}" x2="${r1(c + span / slope)}" y2="${y1}"/>`;
    g += `<line class="gridline" x1="${c}" y1="${y1}" x2="${r1(c + span / slope)}" y2="${y0}"/>`;
  }
  return g + '</g>';
}

export function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
