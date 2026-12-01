// The parts under every lesson: a Python cell, a quiz and the sources list.
import { esc } from './iso.js';
import { runPython } from './pyrun.js';

// An editable Python cell that runs in the page. url: the lesson's .py file.
export async function codeCell(el, url, lead) {
  const head = `<h2>Run it: the same maths in Python</h2>`;
  let src;
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`the server answered ${r.status}`);
    src = await r.text();
  } catch (e) {
    el.innerHTML = `${head}<p class="note bad">Couldn't load the code (${esc(e.message)}). Open the lesson from a web server, not as a file.</p>`;
    return;
  }
  el.innerHTML = `${head}
    <p class="lead">${esc(lead)}</p>
    <textarea class="codecell" id="py-src" spellcheck="false" rows="${src.split('\n').length}" aria-label="Python code, editable">${esc(src)}</textarea>
    <div class="code-bar"><button class="chip-btn" id="py-run">Run</button><button class="chip-btn" id="py-reset">Reset</button><span class="muted" id="py-status" aria-live="polite"></span></div>
    <div class="code-out" id="py-out"></div>`;
  el.querySelector('#py-reset').onclick = () => { el.querySelector('#py-src').value = src; };
  const runBtn = el.querySelector('#py-run');
  runBtn.onclick = async () => {
    const status = el.querySelector('#py-status');
    runBtn.disabled = true;
    try {
      const out = await runPython(el.querySelector('#py-src').value, (m) => { status.textContent = m; });
      el.querySelector('#py-out').textContent = out;
      status.textContent = '';
    } catch (e) {
      status.textContent = `Couldn't start Python here: ${e.message}. Press Run to try again.`;
    } finally {
      runBtn.disabled = false;
    }
  };
}

// Checkpoint questions with hidden answers. items: [{ q, a }]
export function quizBox(el, items) {
  el.innerHTML = `<h2>Check yourself</h2><p class="lead">Work each one out first, then open the answer.</p>` +
    items.map((x, k) => `<div class="quiz-item"><p><b>${k + 1}.</b> ${esc(x.q)}</p><details><summary>Show the answer</summary><p>${esc(x.a)}</p></details></div>`).join('');
}

// The sources every number on the page comes from. mathPath: the lesson's math.js, shown to the reader.
export function sourcesBox(el, sources, checked, mathPath) {
  el.innerHTML = `<h2>Sources</h2><p class="lead">Every number on this page is computed from these, in <code>${esc(mathPath)}</code>. Checked ${esc(checked)}.</p>` +
    `<div class="sources"><ol>${Object.values(sources).map((x) => `<li>${esc(x.label)}: <a href="${x.url}" target="_blank" rel="noopener">${esc(x.url)}</a></li>`).join('')}</ol></div>`;
}

// Inline code in box text: `like this` becomes <code>like this</code> (after escaping).
const withCode = (x) => esc(x).replace(/`([^`]+)`/g, '<code>$1</code>');

// "Use it at work" for engineers. Two forms: a runbook (rows of { see, where, knob, way, cost } plus a loop, lesson 5.22),
// or a practice list { lead, rows: [{ want, do, check }] } for every other lesson.
export function workBox(el, rows, loop) {
  if (!Array.isArray(rows)) {
    const spec = rows;
    el.innerHTML = `<h2>Use it at work</h2><p class="lead">${esc(spec.lead)}</p>` +
      `<div class="runbook-wrap"><table class="runbook work3"><thead><tr><th>You want to</th><th>Do this</th><th>Check</th></tr></thead><tbody>` +
      spec.rows.map((r) => `<tr><td data-k="You want to">${withCode(r.want)}</td><td data-k="Do this">${withCode(r.do)}</td><td data-k="Check">${withCode(r.check)}</td></tr>`).join('') +
      `</tbody></table></div>`;
    return;
  }
  el.innerHTML = `<h2>Use it at work</h2><p class="lead">What you see, where you see it, the first knob to try, and what it costs.</p>` +
    `<div class="runbook-wrap"><table class="runbook"><thead><tr><th>You see</th><th>Where</th><th>First knob</th><th>Which way</th><th>Costs</th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td data-k="You see">${esc(r.see)}</td><td data-k="Where"><code>${esc(r.where)}</code></td><td data-k="First knob"><code>${esc(r.knob)}</code></td><td data-k="Which way">${esc(r.way)}</td><td data-k="Costs">${esc(r.cost)}</td></tr>`).join('') +
    `</tbody></table></div><p class="lead" style="margin-top:10px">Then, every time:</p><ol class="loop">${loop.map((x) => `<li>${esc(x)}</li>`).join('')}</ol>`;
}

// "Go deeper": the papers behind the lesson, for researchers. items: [{ title, url, why }]
export function deeperBox(el, items) {
  el.innerHTML = `<h2>Go deeper</h2><p class="lead">Where this lesson's facts come from, and what each source adds.</p>` +
    `<ol class="deeper-list">${items.map((x) => `<li><a href="${x.url}" target="_blank" rel="noopener">${esc(x.title)}</a>. ${withCode(x.why)}</li>`).join('')}</ol>`;
}
