// What every page shares: the top bar, the light/dark switch and the lesson menu.
import { renderTree } from './course.js';
import { REG } from './registry.js';
import { esc } from './iso.js';

const ICONS = {
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  close: '<path d="M18 6 6 18M6 6l12 12"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9z"/>',
};
const icon = (name) => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`;
// The mark is one block from the drawings.
const MARK = '<svg class="mark" viewBox="0 0 24 26" aria-hidden="true"><path class="m-top" d="M12 1 23 7.4 12 13.8 1 7.4z"/><path class="m-left" d="M1 7.4 12 13.8V25L1 18.6z"/><path class="m-right" d="M23 7.4 12 13.8V25l11-6.4z"/></svg>';

const root = document.documentElement;
const isDark = () => root.dataset.theme === 'dark' || (!root.dataset.theme && matchMedia('(prefers-color-scheme: dark)').matches);

// lesson: the lesson on screen, or null on the start and builds pages.
export function mountShell(lesson = null) {
  const bar = document.getElementById('topbar');
  bar.innerHTML = `<div class="bar-in${lesson ? ' in-lesson' : ''}">
    <a class="brand" href="./" aria-label="LLM Systems, Step by Step: start page">${MARK}<span>LLM Systems, Step by Step</span></a>
    <button type="button" class="btn quiet" id="menu-btn" aria-haspopup="dialog">${icon('menu')}<span>Lessons</span></button>
    ${lesson ? `<span class="here"><span class="n">${esc(lesson.number)}</span> ${esc(lesson.title)}</span><span class="count" id="step-count"></span>`
    : '<a class="btn quiet" href="builds.html">Build it yourself</a><a class="btn quiet" href="guide.html">Best sources</a><a class="btn quiet" href="words.html">Words</a><span class="here"></span>'}
    <button type="button" class="btn quiet icon-only" id="theme-btn" aria-label="Switch between light and dark"></button>
  </div>`;

  const themeBtn = document.getElementById('theme-btn');
  const paintTheme = () => { themeBtn.innerHTML = icon(isDark() ? 'sun' : 'moon'); };
  themeBtn.onclick = () => {
    root.dataset.theme = isDark() ? 'light' : 'dark';
    try { localStorage.setItem('fc:theme', root.dataset.theme); } catch (e) { /* private window */ }
    paintTheme();
  };
  paintTheme();

  const menu = document.createElement('dialog');
  menu.className = 'menu'; menu.id = 'menu';
  menu.setAttribute('aria-label', 'All lessons');
  menu.innerHTML = `<div class="menu-top"><b>Lessons</b><button type="button" class="btn quiet icon-only" id="menu-close" aria-label="Close the lesson menu">${icon('close')}</button></div>
    <div class="menu-find"><input type="search" id="menu-find" placeholder="Find a lesson or a word" aria-label="Find a lesson or a word" autocomplete="off"></div>
    <div class="hits" id="hits" aria-live="polite" hidden></div><nav class="tree" id="tree"></nav>`;
  document.body.append(menu);
  renderTree(menu.querySelector('#tree'), Object.keys(REG), lesson && lesson.number);
  document.getElementById('menu-btn').onclick = () => {
    menu.showModal();
    const here = menu.querySelector('[aria-current]');
    if (here) here.scrollIntoView({ block: 'center' });
  };
  // the search box looks through the lesson titles and the word list (guide/words.json, loaded at the first letter)
  const box = menu.querySelector('#menu-find'), hits = menu.querySelector('#hits'), tree = menu.querySelector('#tree');
  let words = null;
  box.oninput = async () => {
    words ??= fetch('guide/words.json').then((r) => (r.ok ? r.json() : [])).catch(() => []);
    const list = await words, q = box.value.trim().toLowerCase(), has = (...t) => t.join(' ').toLowerCase().includes(q);
    hits.hidden = !q; tree.hidden = !!q;
    if (!q) return;
    const lessons = Object.entries(REG).filter(([n, l]) => n.startsWith(q) || has(l.title)).slice(0, 30);
    const named = list.filter((w) => has(w.t, ...w.a)), about = list.filter((w) => !named.includes(w) && has(w.m)).slice(0, 12);
    const row = (n, step, t, more = '') => `<li><a href="./#/${n}/${step}"><span class="n">${n}</span><span>${esc(t)}${more ? `<small>${esc(more)}</small>` : ''}</span></a></li>`;
    hits.innerHTML = (lessons.length ? `<h4>Lessons</h4><ol class="lessons">${lessons.map(([n, l]) => row(n, 1, l.title)).join('')}</ol>` : '') +
      (named.length + about.length ? `<h4>Words</h4><ol class="lessons">${[...named.slice(0, 30), ...about].map((w) => row(w.n, w.s, w.t, w.m)).join('')}</ol>` : '') ||
      '<p>Nothing found. Try a shorter form.</p>';
  };
  // a click on the dimmed page (the dialog itself, outside its contents), on Close or on a lesson shuts the menu
  menu.onclick = (e) => { if (e.target === menu || e.target.closest('#menu-close, a')) menu.close(); };
}
