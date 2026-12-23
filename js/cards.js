// Tables, text lists and bar charts as real page content instead of a drawing.
// A lesson returns every picture as an SVG string (its test reads that string). asCard() also keeps the plain data
// behind the string, so when a step's picture is exactly one such card the page can show it as HTML: the words wrap,
// the columns line up, and a reader can select and copy them.
import { esc } from './iso.js';

let last = null;
export const asCard = (data, svg) => { last = { ...data, svg }; return svg; };
export const cardOf = (svg) => (last && last.svg === svg ? last : null);

// Headlines are written in small letters for the drawings. Start them with a capital, but leave names like "p99",
// "w1", "ln" and "ms" alone.
const PLAIN_START = /^(?!ln\b|ms\b)(a|[a-z][a-z'’-]+)[,:]?(\s|$)/;
export const cap = (t) => (PLAIN_START.test(t) ? t[0].toUpperCase() + t.slice(1) : String(t));

const SIDE = { start: 'left', middle: 'center', end: 'right' };

function table({ cols, rows, hot = -1 }) {
  const side = cols.map(([, , anchor]) => SIDE[anchor] || 'left');
  const head = cols.some(([label]) => label)
    ? `<thead><tr>${cols.map(([label], j) => `<th scope="col" class="${side[j]}">${esc(label)}</th>`).join('')}</tr></thead>` : '';
  return `<div class="fig-scroll"><table class="fig-table">${head}<tbody>${rows.map((r, i) => `<tr${i === hot ? ' class="hot"' : ''}>${r.map((v, j) =>
    (j === 0 ? `<th scope="row" class="${side[j]}">${esc(v)}</th>` : `<td class="${side[j]}">${esc(v)}</td>`)).join('')}</tr>`).join('')}</tbody></table></div>`;
}

// Lines written as "name: value" line up in two columns; a card where most lines are not is a plain list.
function lines({ lines: list }) {
  const words = list.map((l) => (Array.isArray(l) ? l[0] : l)), pair = words.map((l) => l.match(/^([^:]{2,30}): (\S.*)$/));
  if (words.length > 1 && pair.every(Boolean)) {
    return `<dl class="fig-pairs">${pair.map(([, k, v]) => `<div><dt>${esc(cap(k))}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>`;
  }
  return `<ul class="fig-lines">${words.map((l) => `<li>${esc(l)}</li>`).join('')}</ul>`;
}

function bars({ items }) {
  const most = Math.max(...items.map((x) => x.v)) || 1, room = Math.max(...items.map((x) => String(x.text).length));
  return `<div class="fig-bars" style="--room:${room}ch">${items.map((x) =>
    `<div class="fig-bar"><span>${esc(x.label)}</span><div><i style="--part:${Math.max(0, x.v / most).toFixed(4)};background:${x.color}"></i><b>${esc(x.text)}</b></div></div>`).join('')}</div>`;
}

export function cardHtml(c) {
  const body = c.kind === 'table' ? table(c) : c.kind === 'bars' ? bars(c) : lines(c);
  return `<div class="fig-in"><p class="fig-head">${esc(cap(c.hero))}</p><p class="fig-what">${esc(c.title)}</p>${body}${c.note ? `<p class="fig-note">${esc(c.note)}</p>` : ''}</div>`;
}
