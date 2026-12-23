// The parts under every lesson: a Python cell, a quiz and the sources list.
import { esc } from './iso.js';
import { runPython } from './pyrun.js';

// Colab opens notebooks straight from the public GitHub repo (tools/make-notebooks.py writes one beside each .py file).
const COLAB = 'https://colab.research.google.com/github/shxrif/llm-systems-course/blob/main/';
// Lessons that also ship a real PyTorch version of their code. Colab has PyTorch installed.
const PYTORCH = { 'lessons/t0-tensors-pytorch/': 'real_pytorch', 'lessons/t2-train-tiny-gpt/': 'real_tiny_gpt' };

// Copy text, or a promise of it (Safari only allows a copy that starts inside the click). Says whether it worked.
export async function copyText(text) {
  try {
    const blob = Promise.resolve(text).then((t) => new Blob([t], { type: 'text/plain' }));
    await navigator.clipboard.write([new ClipboardItem({ 'text/plain': blob })]);
    return true;
  } catch { // some browsers block the clipboard API but still allow the older copy command
    try {
      const box = document.createElement('textarea');
      box.value = await text;
      document.body.append(box);
      box.select();
      const ok = document.execCommand('copy');
      box.remove();
      return ok;
    } catch { return false; }
  }
}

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
  const path = String(url).slice(String(url).indexOf('/lessons/') + 1).replace(/[?#].*$/, '');
  const file = path.split('/').pop();
  const dir = path.slice(0, -file.length), torch = PYTORCH[dir];
  el.innerHTML = `${head}
    <p class="lead">${esc(lead)}</p>
    <textarea class="codecell" id="py-src" spellcheck="false" rows="${src.split('\n').length}" aria-label="Python code, editable">${esc(src)}</textarea>
    <div class="code-bar"><button class="chip-btn" id="py-run">Run</button><button class="chip-btn" id="py-reset">Reset</button><button class="chip-btn" id="py-copy">Copy code</button><button class="chip-btn" id="py-save">Download .py</button><a class="chip-btn" id="py-colab" href="${COLAB}${esc(path.replace(/\.py$/, '.ipynb'))}" target="_blank" rel="noopener" title="Opens the lesson's original code">Open in Colab</a><span class="muted" id="py-status" aria-live="polite"></span></div>
    <div class="code-out" id="py-out" aria-live="polite"></div>
    <p class="code-hint">On your own computer: download it, then run <code>python3 ${esc(file)}</code>. It needs Python 3 and nothing else.${torch ? ` The same lesson in real PyTorch: <a href="${COLAB}${dir}${torch}.ipynb" target="_blank" rel="noopener">open ${torch}.py in Colab</a>.` : ''}</p>`;
  el.querySelector('#py-reset').onclick = () => { el.querySelector('#py-src').value = src; };
  // Copy and Download take what is in the box now, so the reader's own edits come along.
  el.querySelector('#py-copy').onclick = async () => {
    const box = el.querySelector('#py-src'), status = el.querySelector('#py-status');
    if (await copyText(box.value)) status.textContent = 'Copied.';
    else { box.focus(); box.select(); status.textContent = 'The browser blocked copying. The code is selected: press Ctrl+C or Cmd+C.'; }
  };
  el.querySelector('#py-save').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([el.querySelector('#py-src').value], { type: 'text/x-python' }));
    a.download = file;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    el.querySelector('#py-status').textContent = `Downloading ${file}`;
  };
  const runBtn = el.querySelector('#py-run');
  runBtn.onclick = async () => {
    const status = el.querySelector('#py-status');
    runBtn.disabled = true;
    try {
      const out = await runPython(el.querySelector('#py-src').value, (m) => { status.textContent = m; });
      const box = el.querySelector('#py-out');
      box.textContent = out;
      box.scrollIntoView({ block: 'nearest' });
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
