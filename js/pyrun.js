// Runs Python in the page with Pyodide, loaded only when the learner presses Run.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
// sha384 of that exact pyodide.js, so a changed file on the CDN is refused.
const PYODIDE_SRI = 'sha384-90so5tCKvl0xs9agU29IMKlAVzhfzFX7QO//YxQkRhJG58bBZrFN+2ZTRB026X5X';
let ready = null;

function loadScript(src, integrity) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.integrity = integrity; s.crossOrigin = 'anonymous';
    s.onload = resolve; s.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(s);
  });
}

export async function runPython(code, onStatus = () => {}) {
  if (!ready) {
    onStatus('Loading Python (first run only)…');
    ready = loadScript(PYODIDE + 'pyodide.js', PYODIDE_SRI).then(() => window.loadPyodide({ indexURL: PYODIDE }));
    ready.catch(() => { ready = null; }); // a failed load can be retried with the next press
  }
  const py = await ready;
  let out = '';
  py.setStdout({ batched: (s) => { out += s + '\n'; } });
  py.setStderr({ batched: (s) => { out += s + '\n'; } });
  onStatus('Running…');
  try { await py.runPythonAsync(code); } catch (e) { out += String(e.message || e); }
  return out.trimEnd();
}
