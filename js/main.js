// Boot: theme toggle, course tree, and the lesson named in the link (#/5.8/3 = lesson 5.8, step 3).
import { mountLesson, stepFromHash } from './player.js';
import { renderTree, TRACKS } from './course.js';
import { REG } from './registry.js';
import { BY_LESSON, PROJECTS, SMOLHUB } from './builds.js';
import { esc } from './iso.js';

const B_LESSONS = ['5.8'];
const numberInHash = () => (location.hash.match(/^#\/([\d.]+[a-z]?)\//) || [])[1];

const root = document.documentElement;
const themeBtn = document.getElementById('theme-btn');
const isDark = () => root.dataset.theme === 'dark' ||
  (!root.dataset.theme && window.matchMedia('(prefers-color-scheme: dark)').matches);
const paintThemeBtn = () => { themeBtn.textContent = isDark() ? '☀' : '☾'; };
themeBtn.addEventListener('click', () => {
  root.dataset.theme = isDark() ? 'light' : 'dark';
  try { localStorage.setItem('fc:theme', root.dataset.theme); } catch (e) {}
  paintThemeBtn();
});
paintThemeBtn();

// Load only the lesson on screen (each lesson is its own module); new visitors start at 0.0, the beginner start.
const want = REG[numberInHash()] ? numberInHash() : '0.0';
if (B_LESSONS.includes(want) || /[?&]b\b/.test(location.search)) root.classList.add('b');
const { lesson } = await import(`../lessons/${REG[want].dir}/lesson.js`);
const treeEl = document.getElementById('tree');
renderTree(treeEl, Object.keys(REG), lesson.number);
if (root.classList.contains('b')) setupBChrome(lesson, treeEl);
// The next link follows the course outline: the next lesson in plan order that is built (lessons added later slot in).
{
  const order = TRACKS.flatMap((t) => t.sections.flatMap((x) => x.lessons));
  const at = order.findIndex(([n]) => n === lesson.number);
  const nx = at < 0 ? null : order.slice(at + 1).find(([n]) => REG[n]);
  if (nx) { lesson.nextLesson = `${nx[0]} ${REG[nx[0]].title}`; lesson.nextHref = `#/${nx[0]}/1`; }
  else if (at >= 0) { lesson.nextLesson = 'End of the built lessons'; lesson.nextHref = undefined; }
}
const k = stepFromHash(lesson);
mountLesson(lesson, { startStep: k == null ? 1 : k + 1 });
{
  const ids = BY_LESSON[lesson.number];
  const el = document.getElementById('builds');
  if (el && ids && ids.length) {
    const items = ids.map((id) => {
      const p = PROJECTS[id];
      if (!p) return '';
      return `<li><a href="${esc(p.page)}" target="_blank" rel="noopener">${esc(p.name)}</a>: ${esc(p.line)} <a href="${esc(p.code)}" target="_blank" rel="noopener">code</a></li>`;
    }).join('');
    el.innerHTML = `<h2>Build it yourself</h2><p class="lead">Rebuilt from scratch and trained by Yuvraj Singh (<a href="${esc(SMOLHUB)}" target="_blank" rel="noopener">SmolHub</a>). Read his code after this lesson.</p><ol>${items}</ol>`;
  }
}
// another lesson's link: load it fresh (each page holds one lesson)
window.addEventListener('hashchange', () => { const n = numberInHash(); if (n && n !== lesson.number && REG[n]) location.reload(); });

function setupBChrome(lesson, treeEl) {
  const topbar = document.querySelector('.topbar');
  topbar.insertAdjacentHTML('beforeend',
    `<button type="button" class="b-menu-btn" id="b-menu-btn" aria-label="Open course menu" aria-expanded="false" aria-controls="tree">☰</button>` +
    `<div class="b-title" id="b-title"><b>${esc(lesson.number)} ${esc(lesson.title)}</b></div>` +
    `<span class="b-spacer"></span>` +
    `<div class="b-step-count" id="b-step-count"></div>`
  );
  const seg = document.createElement('div');
  seg.className = 'b-seg';
  seg.id = 'b-seg';
  seg.setAttribute('role', 'navigation');
  seg.setAttribute('aria-label', 'Lesson steps');
  topbar.insertAdjacentElement('afterend', seg);

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'b-drawer-close';
  closeBtn.setAttribute('aria-label', 'Close course menu');
  closeBtn.textContent = '×';
  treeEl.prepend(closeBtn);

  const backdrop = document.createElement('div');
  backdrop.className = 'b-backdrop';
  backdrop.setAttribute('aria-hidden', 'true');
  document.body.appendChild(backdrop);

  const menuBtn = document.getElementById('b-menu-btn');
  const setDrawer = (open) => {
    root.classList.toggle('drawer-open', open);
    menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  };
  menuBtn.addEventListener('click', () => setDrawer(!root.classList.contains('drawer-open')));
  closeBtn.addEventListener('click', () => setDrawer(false));
  backdrop.addEventListener('click', () => setDrawer(false));
  treeEl.addEventListener('click', (e) => { if (e.target.closest('a')) setDrawer(false); });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && root.classList.contains('drawer-open')) setDrawer(false);
  });
}
