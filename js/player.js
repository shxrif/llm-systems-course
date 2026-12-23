// The step player: renders one lesson (metric strip, stage, stepper, step text, goals) and
// moves between steps. Lessons are plain objects; see lessons/kv-cache/lesson.js.
import { defs, grid, esc, setLabelScale } from './iso.js';

const $ = (id) => document.getElementById(id);
const SIGNS = { '+': ['p', '+'], '-': ['m', '−'], '~': ['t', '~'] };

export function mountLesson(lesson, { startStep = 1 } = {}) {
  let i = Math.min(Math.max(startStep, 1), lesson.steps.length) - 1;
  let lastMetrics = {};

  // static parts
  $('lesson-head').innerHTML = `
    <div class="where">${esc(lesson.track)} / ${esc(lesson.section)} / Lesson ${esc(lesson.number)}</div>
    <h1>${esc(lesson.title)}</h1>
    <p class="summary">${lesson.summary}</p>
    <div class="pills"><span class="pill a">${lesson.minutes} min</span><span class="pill b">${esc(lesson.level)}</span><span class="pill c">${lesson.steps.length} steps</span></div>`;
  $('crumbs').textContent = `${lesson.track} › ${lesson.section} › ${lesson.number} ${lesson.title}`;
  document.title = `${lesson.title} · LLM Systems, Step by Step`;
  $('legend').innerHTML = lesson.legend.map((l) => `<span><i style="background:${l.color}"></i>${esc(l.label)}</span>`).join('');
  $('stepper').innerHTML = lesson.steps.map((s, k) =>
    `<li><button type="button" data-k="${k}" title="${esc(s.title)}"><span class="ball">${k + 1}</span><span class="lab">${esc(s.short)}</span></button></li>`).join('');
  $('stepper').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) go(+b.dataset.k); });
  const isB = document.documentElement.classList.contains('b');
  if (isB && $('b-seg')) {
    $('b-seg').innerHTML = lesson.steps.map((s, k) =>
      `<button type="button" class="b-seg-btn" data-k="${k}" aria-label="Step ${k + 1}: ${esc(s.short)}" title="${esc(s.title)}"></button>`).join('');
    $('b-seg').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) go(+b.dataset.k); });
  }
  $('replay-btn').addEventListener('click', () => drawStage(true));
  document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return; // leave browser shortcuts alone
    if (e.target.closest('input, select, textarea, summary')) return;
    if (e.key === 'ArrowRight') go(i + 1);
    else if (e.key === 'ArrowLeft') go(i - 1);
    else if (e.key === 'r' || e.key === 'R') drawStage(true);
  });
  window.addEventListener('hashchange', () => {
    const k = stepFromHash(lesson);
    if (k != null && k !== i) { i = k; render(); }
  });
  let resizeTimer;
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => drawStage(), 200); });
  for (const [id, fn] of Object.entries(lesson.extras || {})) if ($(id)) fn($(id));

  function go(k) {
    if (k < 0 || k >= lesson.steps.length || k === i) return;
    const refocus = document.activeElement && ['back-btn', 'next-btn'].includes(document.activeElement.id) ? document.activeElement.id : null;
    i = k;
    history.replaceState(null, '', `#/${lesson.number}/${i + 1}`);
    render();
    if (document.documentElement.classList.contains('b')) window.scrollTo({ top: 0 });
    if (refocus) { const b = $(refocus); (b && !b.disabled ? b : $('step-title')).focus(); }
  }

  function drawStage(replay = false) {
    const s = lesson.steps[i];
    const svg = $('stage');
    paint(svg, s.scene, { withDefs: true });
    svg.setAttribute('aria-label', `Diagram for step ${i + 1}: ${s.title}`);
    if (replay && svg.setCurrentTime) svg.setCurrentTime(0);
  }

  function render() {
    const s = lesson.steps[i];
    // metrics: a short value, and an optional small second line
    $('metrics').innerHTML = lesson.metrics.map((m) => {
      const cur = s.metrics[m.key] || { v: '—' };
      const shown = cur.v + (cur.sub || '');
      const changed = lastMetrics[m.key] !== undefined && lastMetrics[m.key] !== shown;
      const tone = cur.tone ? ` ${cur.tone}` : cur.v !== '—' ? ' set' : '';
      return `<div class="metric${tone}${changed ? ' flash' : ''}"><div class="k">${esc(m.label)}</div><div class="v">${esc(cur.v)}</div>` +
        `${cur.sub ? `<div class="s">${esc(cur.sub)}</div>` : ''}</div>`;
    }).join('');
    lastMetrics = Object.fromEntries(lesson.metrics.map((m) => { const c = s.metrics[m.key] || { v: '—' }; return [m.key, c.v + (c.sub || '')]; }));

    drawStage();

    // stepper
    [...$('stepper').querySelectorAll('button')].forEach((b, k) => {
      b.parentElement.className = k < i ? 'done' : k === i ? 'now' : '';
      if (k === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    });
    $('step-count').textContent = `Step ${i + 1} of ${lesson.steps.length}`;
    if (isB && $('b-seg')) {
      [...$('b-seg').querySelectorAll('button')].forEach((b, k) => {
        b.className = `b-seg-btn${k < i ? ' done' : k === i ? ' on' : ''}`;
        if (k === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
      });
    }
    if (isB && $('b-step-count')) $('b-step-count').textContent = `Step ${i + 1} of ${lesson.steps.length}`;
    $('sr-step').textContent = `Step ${i + 1} of ${lesson.steps.length}: ${s.title}`;

    // step text
    const nextTitle = i + 1 < lesson.steps.length ? lesson.steps[i + 1].short : (lesson.nextLesson || 'Done');
    $('step-card').innerHTML = `
      ${isB ? `<div class="b-kicker">Step ${i + 1} · ${esc(s.short)}</div>` : `<div class="step-top"><span>STEP ${i + 1} / ${lesson.steps.length}</span><span class="badge ${s.chapter}">${s.chapter}</span></div>`}
      <h2 id="step-title" tabindex="-1">${esc(s.title)}</h2>
      ${s.body.join('\n')}
      ${s.callout ? `<div class="callout ${s.callout.kind}"><span class="ck">${calloutName(s.callout.kind)}</span>${s.callout.text}</div>` : ''}
      ${s.changes && s.changes.length ? `<div class="changes"><span class="ck">What changed</span><ul>${s.changes.map(([sg, t]) =>
        `<li><span class="sign ${SIGNS[sg][0]}">${SIGNS[sg][1]}</span><span>${t}</span></li>`).join('')}</ul></div>` : ''}
      <div class="nav">
        <button class="nav-btn" id="back-btn" ${i === 0 ? 'disabled' : ''}>← Back</button>
        <button class="nav-btn next" id="next-btn" ${i + 1 >= lesson.steps.length && !lesson.nextHref ? 'disabled' : ''}>Next: ${esc(nextTitle)} →</button>
      </div>
      <div class="keys"><kbd>←</kbd> <kbd>→</kbd> step · <kbd>R</kbd> replay</div>`;
    $('back-btn').onclick = () => go(i - 1);
    $('next-btn').onclick = () => (i + 1 < lesson.steps.length ? go(i + 1) : (location.hash = lesson.nextHref));

    // goals
    $('goals').innerHTML = `<h3>You'll learn</h3><ul>${lesson.goals.map((g) =>
      `<li class="${i + 1 >= g.step ? 'done' : ''}"><span class="box"></span><span>${esc(g.text)}</span></li>`).join('')}</ul>`;
  }

  history.replaceState(null, '', `#/${lesson.number}/${i + 1}`); // a bad or missing hash shows step 1, so say so
  render();
  return { go: (n) => go(n - 1) };
}

// Draw a scene into an svg. Labels are sized so they read at about MIN_LABEL_PX on screen, the
// view zooms onto the drawing, and animations hold still for readers who asked for less motion.
const MIN_LABEL_PX = 11, LABEL_UNITS = 14, W0 = 900;
export function paint(svg, scene, { withDefs = false } = {}) {
  const px = svg.getBoundingClientRect().width || W0;
  let vbW = W0, scale = 0;
  for (let pass = 0; pass < 2; pass++) { // a second pass if the zoom changed how big labels end up
    const want = Math.min(2.2, Math.max(1, (MIN_LABEL_PX / LABEL_UNITS) * (vbW / px)));
    if (Math.abs(want - scale) < 0.05) break;
    scale = want;
    setLabelScale(scale);
    svg.innerHTML = `${withDefs ? defs() : ''}${grid()}<g class="scene">${scene()}</g>`;
    vbW = fitToContent(svg);
  }
  setLabelScale(1);
  if (!svg.pauseAnimations) return;
  const quiet = document.documentElement.classList.contains('still') || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (quiet) { svg.pauseAnimations(); svg.setCurrentTime(0); } else svg.unpauseAnimations();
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

function calloutName(kind) {
  return { tip: 'Good to know', warn: 'Watch out', insight: 'Key idea', next: 'Next' }[kind] || kind;
}
