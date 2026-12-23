// Boot: open what the link asks for. "#/5.8/3" is lesson 5.8, step 3; a link without a lesson opens the start page.
import { mountShell } from './shell.js';
import { REG } from './registry.js';

const $ = (id) => document.getElementById(id);
const lessonInHash = () => { const n = (location.hash.match(/^#\/([\d.]+[a-z]?)(?:\/|$)/) || [])[1]; return REG[n] ? n : null; };
const want = lessonInHash();
history.scrollRestoration = 'manual'; // a lesson opens at its top, not where the last one was left
// each page load holds one lesson (or the start page), so a link to another one loads the page again
window.addEventListener('hashchange', () => { if (lessonInHash() !== want) location.reload(); });

if (want) {
  // only the lesson on screen is loaded; each lesson is its own module
  const [{ lesson }, { mountLesson, stepFromHash }, { TRACKS }, { buildsBox }] = await Promise.all([
    import(`../lessons/${REG[want].dir}/lesson.js`), import('./player.js'), import('./course.js'), import('./builds.js')]);
  // The next link follows the course outline: the next lesson in plan order that is built (lessons added later slot in).
  const order = TRACKS.flatMap((t) => t.sections.flatMap((x) => x.lessons.map(([n]) => n)));
  const next = order.slice(order.indexOf(want) + 1).find((n) => REG[n]);
  lesson.nextLesson = next && `${next} ${REG[next].title}`;
  lesson.nextHref = next && `#/${next}/1`;
  mountShell(lesson);
  for (const id of ['blocks', 'lesson', 'dock']) $(id).hidden = false;
  buildsBox($('builds'), want);
  const k = stepFromHash(lesson);
  mountLesson(lesson, { startStep: k == null ? 1 : k + 1 });
} else {
  mountShell();
  (await import('./start.js')).mountStart($('start'));
}
