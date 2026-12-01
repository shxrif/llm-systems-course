// Lesson 0.0, "Before you start": the single source of truth for every fact and number.
// Facts: saved files under sources/t0-before-you-start/ (README.txt says how each was saved) and the Qwen3-8B and H100 files.
// tests/check-t0-before-you-start.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';

// ---- seeded numbers: Park-Miller, the same recipe in the Python cell ---------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647, seed: 7, otherSeed: 8 };
export const DEMO = { n: 5, rolls: 12, sides: 6 };
export function states(seed, n) {                          // the next n numbers after the seed
  const out = []; let x = seed;
  for (let i = 0; i < n; i++) { x = (x * RNG.mul) % RNG.mod; out.push(x); }
  return out;
}
export const roll = (x) => (x % DEMO.sides) + 1;           // a state turned into a die face

// ---- Qwen3-8B (config.json and weights index) and the H100 page -------------------------------------------------------------
export const QW = { totalBytes: 16381470720, dtypeBytes: 2, vocab: 151936, layers: 36 };
export const UNITS = { gb: 1e9, gibBits: 30 };             // GB = 10^9 bytes; GiB = 2^30 bytes
export const H100 = { memoryGB: 80, bandwidthTBs: 3.35 };  // H100 SXM, from NVIDIA's product page
export const LAPTOP_GB = 16;                               // an example size of our choosing, not a measurement of any machine
export const TOY = { tokens: 100, ms: 20, batch: 8 };      // round numbers of ours for the latency and throughput words

export function story() {
  const a = states(RNG.seed, DEMO.n), again = states(RNG.seed, DEMO.n), b = states(RNG.otherSeed, DEMO.n);
  const rolls = states(RNG.seed, DEMO.rolls).map(roll);
  const rows = a.map((x, i) => ({ i: i + 1, seed7: x, seed8: b[i] }));
  const params = QW.totalBytes / QW.dtypeBytes;
  const gb = QW.totalBytes / UNITS.gb, gib = QW.totalBytes / 2 ** UNITS.gibBits;
  const mem = {
    gb, gib, gap: gb / gib, shareDec: gb / H100.memoryGB, shareBin: QW.totalBytes / (H100.memoryGB * 2 ** UNITS.gibBits),
    fp8gb: gb / 2, laptopOver: gb - LAPTOP_GB, fits: gb <= LAPTOP_GB,
  };
  const sweepMs = (QW.totalBytes / (H100.bandwidthTBs * 1e12)) * 1000;
  const latencyS = (TOY.tokens * TOY.ms) / 1000, tps = TOY.tokens / latencyS, tpsBatch = tps * TOY.batch;
  return { a, again, b, same: a.join() === again.join(), differ: a.filter((x, i) => x !== b[i]).length, rows, rolls, params, mem, sweepMs, latencyS, tps, tpsBatch };
}

// The lines the Python cell must print (the test compares them word for word).
export function pyLines() {
  const s = story(), j = (v) => v.join(' ');
  return [
    `seed ${RNG.seed} gives ${DEMO.n} numbers: ${j(s.a)}`,
    `seed ${RNG.seed} again: same ${DEMO.n} numbers: ${s.same ? 'True' : 'False'}`,
    `seed ${RNG.otherSeed} gives ${DEMO.n} numbers: ${j(s.b)}`,
    `${DEMO.rolls} rolls of a ${DEMO.sides}-sided die, seed ${RNG.seed}: ${j(s.rolls)}`,
    `Qwen3-8B weights: ${fmtInt(QW.totalBytes)} bytes / ${QW.dtypeBytes} bytes per BF16 number = ${fmtInt(s.params)} numbers`,
    `in GB (10^9 bytes): ${s.mem.gb.toFixed(2)}; in GiB (2^30 bytes): ${s.mem.gib.toFixed(2)}`,
    `share of ${H100.memoryGB} GB: ${(s.mem.shareDec * 100).toFixed(1)}% (decimal GB), ${(s.mem.shareBin * 100).toFixed(1)}% (if GiB)`,
    `reading every weight once at ${H100.bandwidthTBs} TB/s takes ${s.sweepMs.toFixed(2)} ms`,
    `${TOY.tokens} tokens at ${TOY.ms} ms each: ${s.latencyS.toFixed(2)} s for one request, ${s.tps.toFixed(1)} tokens per second`,
  ];
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const fmtGB = (x) => `${x.toFixed(2)} GB`;
export const fmtGiB = (x) => `${x.toFixed(2)} GiB`;
export const pct = (x) => `${(x * 100).toFixed(1)}%`;
export const ms2 = (x) => `${x.toFixed(2)} ms`;
export const sec = (x) => `${x.toFixed(2)} s`;
export const CMD = { local: 'python3 file.py', print: 'print()', imp: 'import math', run: 'Run', reset: 'Reset' };
export const FORMULA = {
  park: 'next = (current × 48271) mod 2147483647',
  die: 'face = state mod 6 + 1',
  bytes: 'parameters × bytes per number',
  gb: 'bytes ÷ 10^9',
  gib: 'bytes ÷ 2^30',
  sweep: 'bytes of weights ÷ memory bandwidth',
  latency: 'latency = tokens × time per token',
  tput: 'throughput = tokens ÷ latency',
};
export const EXPR = {
  pyodide: 'Pyodide 0.27.7',
  pyodideFirst: 'version 0.27.0',
  python: 'Python 3.12.7',
  localPy: 'Python 3.13',
  params: `${fmtInt(QW.totalBytes)} bytes ÷ ${QW.dtypeBytes} bytes per BF16 number`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't0-before-you-start/';
export const Q = {
  pyWhat: ['Pyodide is a Python distribution for the browser and Node.js based on WebAssembly.', T + 'pyodide-0.27.7-home.txt'],
  pyBroken: ['The following modules can be imported, but are not functional due to the limitations of the WebAssembly VM', T + 'pyodide-0.27.7-python-compatibility.txt'],
  pyUp: ['Upgrade to Python 3.12.7.', T + 'pyodide-0.27.7-changelog.txt'],
  lehmer: ['suggest the use of the multiplier a = 48271 in place of 16807', T + 'wikipedia-lehmer-rng.txt'],
  token: ['A part of a sentence, usually a word, but can also be a subword (non-common words are often split in subwords) or a punctuation symbol.', T + 'hf-transformers-4.57.1-glossary.txt'],
  inference: ['Inference is the process of evaluating a model on new data after training is complete.', T + 'hf-transformers-4.57.1-glossary.txt'],
  pretrained: ['A model that has been pretrained on some data (for instance all of Wikipedia).', T + 'hf-transformers-4.57.1-glossary.txt'],
  nextWord: ['reading the text and trying to predict the next word', T + 'hf-transformers-4.57.1-glossary.txt'],
  dtype: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
  vocab: ['"vocab_size": 151936', 'Qwen_Qwen3-8B-config.json'],
  layers: ['"num_hidden_layers": 36', 'Qwen_Qwen3-8B-config.json'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
  h100Mem: ['GPU Memory 80GB 94GB', 't3-bytes-inference/nvidia-h100.txt'],
  h100Bw: ['GPU Memory Bandwidth 3.35TB/s', 't3-bytes-inference/nvidia-h100.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  pyodide: { label: 'Pyodide 0.27.7 documentation, home page', url: 'https://pyodide.org/en/0.27.7/' },
  pycompat: { label: 'Pyodide 0.27.7, Pyodide Python compatibility', url: 'https://pyodide.org/en/0.27.7/usage/wasm-constraints.html' },
  pychange: { label: 'Pyodide 0.27.7, change log (version 0.27.0 upgrades Python)', url: 'https://pyodide.org/en/0.27.7/project/changelog.html' },
  lehmer: { label: 'Wikipedia: Lehmer random number generator (revision 1374725161)', url: 'https://en.wikipedia.org/w/index.php?title=Lehmer_random_number_generator&oldid=1374725161' },
  glossary: { label: 'Hugging Face Transformers v4.57.1 documentation, Glossary', url: 'https://huggingface.co/docs/transformers/v4.57.1/en/glossary' },
  qwenConfig: { label: 'Qwen/Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwenIndex: { label: 'Qwen/Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  h100: { label: 'NVIDIA H100 product page (specification table, H100 SXM and H100 NVL columns)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
};

export const WORK = {
  lead: 'Use this when you start any lesson, move a cell to your own machine, or judge whether a model fits the hardware you have.',
  rows: [
    { want: 'Check that a code cell does what the text says.', do: 'Press Run, change one constant such as the seed, and press Run again. Press Reset to get the original back.', check: 'The output changes where you expect it to, and the first run matches the numbers printed in the lesson.' },
    { want: 'Run a cell on your own computer.', do: 'Copy the cell text into a file and run it with Python from a terminal. The cells use the standard library only, so nothing needs installing.', check: 'The printed lines match the page, apart from the line that names the Python version.' },
    { want: 'Find out whether a model fits on a GPU.', do: 'Multiply the number of parameters by the bytes per number, then compare the result with the memory in the vendor datasheet. Leave room for the cache the engine keeps per request.', check: 'Compare the weights figure with the size of the weight files for the same checkpoint.' },
    { want: 'Judge a speed number from a blog or a paper.', do: 'Look for the model, the hardware, the engine and the batch size next to the number. Take a number without these as unmeasured for your case.', check: 'You can say in one sentence which setup produced it, and whether yours is the same.' },
  ],
};

export const DEEPER = [
  { title: 'Pyodide documentation', url: SOURCES.pyodide.url, why: 'What Pyodide is and how Python runs inside a web page.' },
  { title: 'Pyodide Python compatibility', url: SOURCES.pycompat.url, why: 'The standard-library modules that do not work in the browser, and why.' },
  { title: 'Lehmer random number generator', url: SOURCES.lehmer.url, why: 'The recipe behind the seeded numbers in this course, with its history and its known weaknesses.' },
  { title: 'Hugging Face glossary', url: SOURCES.glossary.url, why: 'Short definitions of many words used around language models, from the library most people load them with.' },
];

// Glossary step: the plain wording is ours; each lesson number is from the lesson titles in js/course.js.
export const GLOSSARY = [
  { word: 'tensor', plain: 'A block of numbers with any number of directions: a list, a table, a stack of tables.', lessons: '0.10' },
  { word: 'batch', plain: 'Several examples (in training) or requests (in serving) handled together in one step.', lessons: '1.5 and 5.3' },
  { word: 'epoch', plain: 'One pass over the whole training data. No lesson title names it, so it has no lesson of its own.', lessons: 'none' },
  { word: 'parameter vs activation', plain: 'A parameter is a learned number stored in the model. An activation is a number worked out on the way, for one input, and thrown away after.', lessons: '0.0 and 3.4' },
  { word: 'FLOP vs FLOPS', plain: 'A FLOP is one floating-point operation, or a count of them. FLOPS, with a capital S, is how many a chip does per second.', lessons: '0.2 and 3.1' },
  { word: 'logits', plain: 'The raw scores the model gives each token before softmax turns them into probabilities.', lessons: '0.5' },
  { word: 'token', plain: 'What the model reads and writes: a word, part of a word, or a punctuation mark.', lessons: '2.1 and 2.2' },
];

export function quiz() {
  const s = story(), m = s.mem;
  return [
    { q: 'Why does a code cell in this course use only the standard library?',
      a: `The cells run in the page with ${EXPR.pyodide}, a Python for the browser. It runs ${EXPR.python}, and some standard modules, such as threading and sockets, import but do not work there. Plain arithmetic, lists and printing all work, and so does the same file on your own computer.` },
    { q: `Seed ${RNG.seed} gives ${s.a[0]} as its first number. What does the next run with the same seed give, and why?`,
      a: `The same ${s.a[0]}, then the same ${DEMO.n} numbers in the same order. The recipe ${FORMULA.park} has no hidden input, so the seed fixes the whole list. Seed ${RNG.otherSeed} gives a different list: ${s.differ} of the ${DEMO.n} numbers differ.` },
    { q: `Qwen3-8B's weights file is ${fmtInt(QW.totalBytes)} bytes. How many GB and how many GiB is that?`,
      a: `${fmtGB(m.gb)} (${FORMULA.gb}) and ${fmtGiB(m.gib)} (${FORMULA.gib}). The GiB unit is bigger, so the same bytes make a smaller number. Check which one a source uses before you compare.` },
    { q: `One request makes ${TOY.tokens} tokens at ${TOY.ms} ms each. What are its latency and throughput?`,
      a: `Latency is ${sec(s.latencyS)} (${FORMULA.latency}); throughput is ${s.tps.toFixed(1)} tokens per second (${FORMULA.tput}). These are round numbers of ours, not a measurement.` },
    { q: `A laptop has ${LAPTOP_GB} GB of memory. Can it hold the BF16 weights of Qwen3-8B, and what changes at half the bytes per number?`,
      a: `No: the weights alone are ${fmtGB(m.gb)}, which is ${fmtGB(m.laptopOver)} over, before anything else is loaded. Stored in eight bits (lesson 0.7) they would be ${fmtGB(m.fp8gb)}. The ${LAPTOP_GB} GB is our example size, not a particular machine.` },
  ];
}
