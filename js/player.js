// The lesson page: shows one step at a time (picture, notes, words) and moves between steps.
// Lessons are plain objects; see lessons/kv-cache/lesson.js.
import { defs, grid, esc, setLabelScale } from './iso.js';
import { cardOf, cardHtml } from './cards.js';
import { REG } from './registry.js';
import { copyText } from './extras.js';

const $ = (id) => document.getElementById(id);
const SIGNS = { '+': '+', '-': '−', '~': '~' };
const CALLOUTS = { tip: 'Good to know', warn: 'Watch out', insight: 'Key idea', next: 'Next' };

export function mountLesson(lesson, { startStep = 1 } = {}) {
  const steps = lesson.steps;
  let i = Math.min(Math.max(startStep, 1), steps.length) - 1;

  document.title = `${lesson.title} · LLM Systems, Step by Step`;
  $('lesson-head').innerHTML = `
    <p class="meta">Lesson ${esc(lesson.number)} · ${esc(lesson.level)} · about ${lesson.minutes} minutes</p>
    <h1>${esc(lesson.title)}</h1>
    <p class="summary">${lesson.summary}</p>`;
  $('blocks').innerHTML = steps.map((s, k) =>
    `<button type="button" data-k="${k}" aria-label="Step ${k + 1}: ${esc(s.title)}" title="${k + 1}. ${esc(s.title)}"></button>`).join('');
  $('blocks').onclick = (e) => { const b = e.target.closest('button'); if (b) go(+b.dataset.k); };
  $('replay-btn').onclick = () => drawPicture(true);
  $('back-btn').onclick = () => go(i - 1);
  $('next-btn').onclick = () => (i + 1 < steps.length ? go(i + 1) : (location.hash = lesson.nextHref || '#/'));
  $('code-btn').onclick = () => { const box = $('code').closest('details'); box.open = true; box.scrollIntoView(); };
  document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return; // leave browser shortcuts alone
    if (e.target.closest('input, select, textarea, summary, dialog')) return;
    if (e.key === 'ArrowRight') go(i + 1);
    else if (e.key === 'ArrowLeft') go(i - 1);
    else if (e.key === 'r' || e.key === 'R') drawPicture(true);
  });
  window.addEventListener('hashchange', () => {
    const k = stepFromHash(lesson);
    if (k != null && k !== i) { i = k; render(); window.scrollTo(0, 0); }
  });
  // draw again when the width changes; a phone also reports a resize each time its address bar slides away
  let timer, width = window.innerWidth;
  window.addEventListener('resize', () => {
    if (window.innerWidth === width) return;
    width = window.innerWidth;
    clearTimeout(timer);
    timer = setTimeout(() => drawPicture(), 200);
  });

  for (const [id, fn] of Object.entries(lesson.extras || {})) if ($(id)) fn($(id));
  // a try-it picture measures the space it has, and a closed box has none: let it measure again when the box opens
  $('tryit').closest('details').ontoggle = () => window.dispatchEvent(new Event('resize'));
  const tryTitle = $('tryit').querySelector('h2');
  if (tryTitle) $('tryit-hint').textContent = tryTitle.textContent.replace(/^Try it: /, '').replace(/^./, (c) => c.toUpperCase());

  // the whole lesson as text, written by tools/make-text.mjs
  const textFile = `text/${lesson.number}.md`;
  $('lesson-text').href = textFile;
  $('copy-lesson').onclick = async () => {
    const text = fetch(textFile).then((r) => { if (!r.ok) throw new Error(r.status); return r.text(); });
    $('copy-said').textContent = (await copyText(text)) ? 'Copied the whole lesson.' : 'Copying is blocked here. Open the plain text and copy it from there.';
  };

  function go(k) {
    if (k < 0 || k >= steps.length || k === i) return;
    i = k;
    history.replaceState(null, '', `#/${lesson.number}/${i + 1}`);
    render();
    window.scrollTo(0, 0);
  }

  function drawPicture(replay = false) {
    const s = steps[i], svg = $('stage');
    const drawn = paint(svg, s.scene, { withDefs: true, ratio: 'box' });
    svg.setAttribute('aria-label', `Picture for step ${i + 1}: ${s.title}`);
    $('replay-btn').hidden = !/<animate|animation-delay/.test(drawn); // only pictures that move
    if (replay && drawn && svg.setCurrentTime) svg.setCurrentTime(0);
    // the colour key: only the colours this picture uses
    const used = lesson.legend.filter((l) => drawn.includes(l.color) || (l.color === 'var(--c-kv)' && drawn.includes('reserved')));
    $('legend').innerHTML = used.map((l) => `<span><i style="background:${l.color}"></i>${esc(l.label)}</span>`).join('');
    $('legend').hidden = !used.length;
  }

  function render() {
    const s = steps[i], last = i === steps.length - 1, changes = i ? s.changes || [] : [];
    $('lesson-head').classList.toggle('sr-only', i > 0); // the title and summary open the lesson, then make room
    drawPicture();

    $('notes').innerHTML =
      (s.callout ? `<section class="callout ${s.callout.kind}"><h3>${CALLOUTS[s.callout.kind] || esc(s.callout.kind)}</h3><p>${linkLessons(s.callout.text)}</p></section>` : '') +
      (changes.length ? `<section class="changes"><h3>What changed</h3><ul>${changes.map(([sign, t]) => `<li><span>${SIGNS[sign]}</span>${t}</li>`).join('')}</ul></section>` : '') +
      (i === 0 ? `<section class="goals"><h3>In this lesson</h3><ul>${lesson.goals.map((g) => `<li>${esc(g.text)}</li>`).join('')}</ul></section>` : '');
    $('step-title').textContent = s.title;
    $('step').innerHTML = linkLessons(s.body.join('\n'));
    $('notes').insertAdjacentHTML('beforeend', numbersList(s));

    [...$('blocks').children].forEach((b, k) => {
      b.className = k < i ? 'done' : '';
      if (k === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    });
    $('step-count').textContent = `Step ${i + 1} of ${steps.length}`;
    $('sr-step').textContent = `Step ${i + 1} of ${steps.length}: ${s.title}`;
    $('back-btn').disabled = i === 0;
    $('next-btn').textContent = last ? (lesson.nextHref ? `Next lesson: ${lesson.nextLesson}` : 'Back to all lessons') : `Next: ${steps[i + 1].short} →`;
    if (last) for (const id of ['code', 'quiz']) $(id).closest('details').open = true; // time to practise
    try { localStorage.setItem('fc:last', `${lesson.number}/${i + 1}`); } catch (e) { /* private window */ }
  }

  // The numbers a lesson keeps track of (its metrics), when neither the picture nor the words of this step show them.
  function numbersList(s) {
    const seen = document.querySelector('.picture').textContent + ['step-title', 'step', 'notes'].map((id) => $(id).textContent).join(' ');
    const left = lesson.metrics.map((m) => ({ label: m.label, v: '', sub: '', ...s.metrics[m.key] }))
      .filter(({ v }) => (String(v).match(/\d(?:[\d.,]*\d)?/g) || []).some((x) => !seen.includes(x)));
    if (!left.length) return '';
    const says = ({ label, sub }) => sub && !/^(what|how|where|which|the)\b/i.test(sub) && sub.toLowerCase() !== label.toLowerCase();
    return `<section class="numbers"><h3>Numbers at this step</h3><dl>${left.map((x) =>
      `<div><dt>${esc(x.label)}${says(x) ? `<small>${esc(x.sub)}</small>` : ''}</dt><dd>${esc(x.v)}</dd></div>`).join('')}</dl></section>`;
  }

  // "lesson 5.12" in the words becomes a link to that lesson
  function linkLessons(html) {
    return html.replace(/\blessons? \d+\.\d+[a-z]?(?:(?:, and|, or|,| and| to| or| through) \d+\.\d+[a-z]?)*/gi, (words) =>
      words.replace(/\d+\.\d+[a-z]?/g, (n) => (REG[n] && n !== lesson.number ? `<a href="#/${n}/1">${n}</a>` : n)));
  }

  history.replaceState(null, '', `#/${lesson.number}/${i + 1}`); // a bad or missing step shows step 1, so say so
  render();
}

// Draw a scene. A scene that is one plain table, list or bar chart becomes HTML beside the svg (js/cards.js); anything
// else is drawn in the svg. Labels are sized so they read at 11 to 12 px or more on screen, the view zooms onto the
// drawing, and animations hold still for readers who asked for less motion. Returns the svg markup, or '' for HTML.
const LABEL_UNITS = 14, W0 = 900;
export function paint(svg, scene, { withDefs = false, ratio } = {}) {
  const card = cardOf(scene()), fig = htmlTwin(svg);
  svg.style.display = card ? 'none' : '';
  fig.hidden = !card;
  fig.innerHTML = card ? cardHtml(card) : '';
  if (card) { svg.innerHTML = ''; return ''; }

  const box = svg.getBoundingClientRect(), px = box.width || W0;
  const H = ratio === 'box' && box.height ? (W0 * box.height) / px : undefined;
  let vbW = W0, scale = 0;
  for (let pass = 0; pass < 2; pass++) { // a second pass if the zoom changed how big labels end up
    const want = Math.min(2.2, Math.max(1, ((px > 500 ? 12 : 11) / LABEL_UNITS) * (vbW / px)));
    if (Math.abs(want - scale) < 0.05) break;
    scale = want;
    setLabelScale(scale);
    svg.innerHTML = `${withDefs ? defs() : ''}${grid()}<g class="scene">${scene()}</g>`;
    vbW = fitToContent(svg, W0, H);
  }
  setLabelScale(1);
  if (svg.pauseAnimations) {
    const quiet = document.documentElement.classList.contains('still') || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (quiet) { svg.pauseAnimations(); svg.setCurrentTime(0); } else svg.unpauseAnimations();
  }
  return svg.innerHTML;
}

// The HTML place for a picture that is a card, kept right after its svg.
function htmlTwin(svg) {
  let el = svg.nextElementSibling;
  if (!el || !el.classList.contains('fig')) {
    el = document.createElement('div');
    el.className = 'fig';
    svg.after(el);
  }
  return el;
}

// Zoom the stage onto what the scene draws, keeping the 900:560 shape so the page doesn't jump
// between steps. Returns the new viewBox width.
export function fitToContent(svg, W = W0, H = 560, pad = 14) {
  const scene = svg.querySelector('.scene');
  // Measure the finished drawing: no entry animation half-way, and no animated dots, which
  // getBBox would count at (0,0) because SMIL moves them.
  svg.classList.add('measuring');
  const dots = [...scene.querySelectorAll('.dot')];
  dots.forEach((d) => d.setAttribute('display', 'none'));
  let bb = null;
  try { bb = scene.getBBox(); } catch (e) { /* not rendered yet */ }
  dots.forEach((d) => d.removeAttribute('display'));
  svg.classList.remove('measuring');
  if (!bb || !bb.width || !bb.height) { svg.setAttribute('viewBox', `0 0 ${W} ${H}`); return W; }
  let w = bb.width + pad * 2, h = bb.height + pad * 2;
  const ratio = W / H;
  if (w / h > ratio) h = w / ratio; else w = h * ratio;
  w = Math.min(w, W * 1.6); h = Math.min(h, H * 1.6);
  const cx = bb.x + bb.width / 2, cy = bb.y + bb.height / 2;
  svg.setAttribute('viewBox', `${(cx - w / 2).toFixed(1)} ${(cy - h / 2).toFixed(1)} ${w.toFixed(1)} ${h.toFixed(1)}`);
  return w;
}

export function stepFromHash(lesson) {
  const m = location.hash.match(/^#\/([\d.]+[a-z]?)\/(\d+)$/);
  if (!m || m[1] !== lesson.number) return null;
  const k = +m[2] - 1;
  return k >= 0 && k < lesson.steps.length ? k : null;
}
