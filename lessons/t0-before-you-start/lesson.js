// Lesson 0.0: before you start. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-before-you-start.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, RNG, DEMO, QW, H100, LAPTOP_GB, TOY,
  SOURCES, CHECKED, WORK, DEEPER, GLOSSARY, fmtInt, fmtGB, fmtGiB, pct, ms2, sec,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), M = s.mem;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ where: metric(a, 'topic'), cost: metric(b, 'what it costs'), result: metric(c, 'what you get') });
const list = (v) => v.map((x) => fmtInt(x)).join(', ');

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'What do you need to start?',
    body: [
      `<p>Very little. This course is a web page, and its code cells run Python inside that page. You install nothing, and you do not need a GPU (the graphics chip that runs large models).</p>`,
      `<p>Our reading of the page's loader, which is our own code: the first time you press ${raw(CMD.run)}, the page downloads Pyodide (the browser version of Python, explained next) from the jsDelivr file server. After that the cell runs on your own computer, inside the browser. So the first run needs an internet connection.</p>`,
      `<p>The GPU numbers in later tracks are not runs of ours. Each one is either published (with the model, the hardware, the engine and the batch size named beside it) or our arithmetic from a datasheet or a paper. This lesson ran nothing on a GPU either.</p>`,
      `<p>This lesson covers how the code cells work, how many bytes a model takes in memory (our running example is Qwen3-8B), and the words the later lessons use without stopping to explain.</p>`,
    ],
    callout: { kind: 'insight', text: 'A browser is the whole kit. Anything that needs a GPU is arithmetic or a cited measurement.' },
    changes: [['+', 'no install, no GPU']], metrics: chips('your browser', 'no install', 'Python runs'),
    scene: () => textCard('What you need', ['a web browser', 'internet for the first Run', 'no install, no GPU'], 'nothing to install'),
  },
  {
    short: 'Code cells', chapter: 'concept', title: 'A code cell runs Python in the page',
    body: [
      `<p>The cells use ${EXPR.pyodide}. Its home page says: "${say('pyWhat')}" In plain words, it is a full Python that lives in the page, so your computer runs the code.</p>`,
      `<p>Which Python? The Pyodide change log lists "${say('pyUp')}" under ${EXPR.pyodideFirst}. Our reading: no later entry of the same series changes that, so the page runs ${EXPR.python}.</p>`,
      `<p>Some parts of Python do not work in the browser. The documentation: "${say('pyBroken')}" and the list names threading, multiprocessing and sockets. Our cells need none of them: they do arithmetic and call ${raw(CMD.print)}.</p>`,
      `<p>The cell is a text box you can edit. ${raw(CMD.run)} runs your text. ${raw(CMD.reset)} puts the original back. Change a constant and run again; that is the quickest way to see what it does.</p>`,
    ],
    callout: { kind: 'tip', text: 'The cell is real Python that you may break. If it breaks, press Reset.' },
    changes: [['+', 'Run, edit, Reset']], metrics: chips('the page', 'first Run loads Python', 'edit and rerun'),
    scene: () => textCard('What happens at Run', ['first time: Python is downloaded', 'your text runs in the page', 'print output appears below'], 'Python in the page'),
  },
  {
    short: 'Your machine', chapter: 'concept', title: 'The same file runs on your computer',
    body: [
      `<p>Copy the cell text into a file and run it with ${raw(CMD.local)}. The cells use the standard library only (the modules that come with Python, such as ${raw(CMD.imp)}), so nothing needs installing.</p>`,
      `<p>Our tests run each cell on our machine with ${EXPR.localPy} and compare every printed line with the number the lesson shows. A mismatch fails the test. Our reading: any recent Python should print the same lines; the one line that differs is the one that names the Python version.</p>`,
      `<p>If you have no Python on your computer, the cell in the page is enough for this course.</p>`,
    ],
    callout: { kind: 'insight', text: 'The page and your terminal run the same file, so the numbers in the text can be checked by you.' },
    changes: [['+', CMD.local]], metrics: chips('your terminal', 'a Python install', 'same printed lines'),
    scene: () => tableCard('Same cell, two places', [['where', 14, 'start'], ['Python', 236, 'end'], ['how', 406, 'end']], [
      ['in the page', EXPR.python, CMD.run],
      ['on your computer', 'your own', CMD.local],
    ], 'same file, two places'),
  },
  {
    short: 'Seeds', chapter: 'concept', title: 'Seeded numbers: same seed, same list',
    body: [
      `<p>Some demos need random-looking numbers. A computer makes them by a fixed rule from a starting number called the <b>seed</b>. The same seed gives the same list, every time, on every machine. This course uses one rule everywhere: ${raw(FORMULA.park)}. The multiplier and modulus are the ones the Park-Miller generator uses; the Wikipedia page on this family quotes its authors: they "${say('lehmer')}".</p>`,
      `<p>Seed ${RNG.seed} gives ${list(s.a)}. Run it again and you get the same ${DEMO.n} numbers. Seed ${RNG.otherSeed} gives a different list: ${s.differ} of the ${DEMO.n} numbers differ.</p>`,
      `<p>To roll a die, take the number modulo ${DEMO.sides} and add one: ${raw(FORMULA.die)}. The first ${DEMO.rolls} rolls from seed ${RNG.seed} are ${s.rolls.join(', ')}. Our reading: a rule this simple is fine for a demo and is not a source of secrets such as passwords.</p>`,
      `<p>The page's JavaScript and the Python cell use the same recipe, so a number printed in the text matches your cell to the last digit.</p>`,
    ],
    callout: { kind: 'insight', text: 'A seed is a promise: same start, same list. That is why the text can match your cell exactly.' },
    changes: [['+', FORMULA.park]], metrics: chips(`seed ${RNG.seed}`, 'one multiply a draw', 'the same list'),
    scene: () => tableCard('Two seeds, same rule', [['draw', 14, 'start'], [`seed ${RNG.seed}`, 250, 'end'], [`seed ${RNG.otherSeed}`, 406, 'end']],
      s.rows.map((r) => [String(r.i), fmtInt(r.seed7), fmtInt(r.seed8)]), 'same seed, same list'),
  },
  {
    short: 'Labels', chapter: 'concept', title: 'Every number carries a label',
    body: [
      `<p>The numbers on a lesson page come from one file, named in the Sources box at the end. Our tests check that every quoted sentence appears word for word in a saved copy of its source, and that the Python cell prints the same lines as the page.</p>`,
      `<p>Four labels tell you what kind of number you are reading. <b>Published</b>: it is in a named source. <b>Our arithmetic</b>: we computed it from published numbers, and the sum is shown. <b>Our reading</b>: how we understand a source, which you may check against it. <b>Round numbers of ours</b>: made up to show an idea, never a measurement.</p>`,
      `<p>When a lesson borrows a measurement, it names the model, the hardware, the engine and the batch size next to it. A speed without those four has no meaning for your setup.</p>`,
    ],
    callout: { kind: 'warn', text: 'A measurement belongs to its setup. Take the setup with the number, or leave the number.' },
    changes: [['+', 'four labels on every number']], metrics: chips('every lesson', 'a second of reading', 'know what you trust'),
    scene: () => textCard('Labels in this course', ['published: from a named source', 'our arithmetic: we computed it', 'our reading: how we understand it', 'round numbers: made up to show an idea'], 'every number has a label'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Does the model fit? Weights and memory',
    body: [
      `<p>Our running example is Qwen3-8B. Its config says ${raw(say('dtype'))}, so each number takes two bytes (that is BF16, lesson 0.7). Its weights index says ${raw(say('total'))}. Our arithmetic: ${EXPR.params} = ${fmtInt(s.params)} numbers.</p>`,
      `<p>Units matter. A <b>GB</b> here is ${raw(FORMULA.gb)}; a <b>GiB</b> is ${raw(FORMULA.gib)}. The same bytes make ${fmtGB(M.gb)} and ${fmtGiB(M.gib)}. Always check which one a source means.</p>`,
      `<p>NVIDIA's H100 page has the row ${raw(say('h100Mem'))}: our reading of the page's column order is that the first value is the H100 SXM card and the second the H100 NVL card. For the SXM card the weights take ${pct(M.shareDec)} of ${H100.memoryGB} GB. The page does not say which unit it means; if it meant GiB the share would be ${pct(M.shareBin)}. The rest of the memory holds the KV cache (explained in the cost words below) and working space.</p>`,
      `<p>A laptop with ${LAPTOP_GB} GB (a size we picked, not a particular machine) cannot hold the BF16 weights alone: they are ${fmtGB(M.laptopOver)} too big. Stored in eight bits instead (lesson 0.7) they would take ${fmtGB(M.fp8gb)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'The weights are the floor of the memory bill, not the whole bill.' },
    changes: [['+', FORMULA.bytes]], metrics: chips('Qwen3-8B weights', fmtGB(M.gb), `${pct(M.shareDec)} of ${H100.memoryGB} GB`),
    scene: () => barsCard('Memory in GB', [
      { label: 'weights, BF16', v: M.gb, text: fmtGB(M.gb), color: COL.changed },
      { label: 'laptop example', v: LAPTOP_GB, text: fmtGB(LAPTOP_GB), color: COL.mixed },
      { label: 'H100 SXM', v: H100.memoryGB, text: fmtGB(H100.memoryGB), color: COL.hit },
    ], 'weights vs memory'),
  },
  {
    short: 'Model words', chapter: 'concept', title: 'Words about the model',
    body: [
      `<p>A <b>parameter</b> (also called a <b>weight</b>) is one learned number inside the model. Qwen3-8B has ${fmtInt(s.params)} of them, by our arithmetic above.</p>`,
      `<p>A <b>token</b> is what the model reads and writes. The Hugging Face glossary: "${say('token')}"</p>`,
      `<p>The <b>vocabulary</b> is the list of all tokens the model knows. The config has ${raw(say('vocab'))}, which we read as ${fmtInt(QW.vocab)} entries. A <b>layer</b> is one block that the model repeats; the config has ${raw(say('layers'))}, which we read as ${QW.layers} such blocks.</p>`,
      `<p>A <b>checkpoint</b> is the set of saved files of a trained model: the weights and the config. <b>BF16</b> is a way to store one number in two bytes (lesson 0.7).</p>`,
    ],
    callout: { kind: 'insight', text: 'Qwen3-8B is just numbers: a table of parameters, a vocabulary and a stack of repeated layers.' },
    changes: [['+', 'parameter, token, vocabulary, layer, checkpoint']], metrics: chips('Qwen3-8B', `${QW.layers} layers`, `${fmtInt(QW.vocab)} entries`),
    scene: () => tableCard('Qwen3-8B in numbers', [['what', 14, 'start'], ['value', 406, 'end']], [
      ['parameters', fmtInt(s.params)],
      ['vocabulary', fmtInt(QW.vocab)],
      ['layers', String(QW.layers)],
      ['bytes per number', String(QW.dtypeBytes)],
    ], 'the words, with numbers'),
  },
  {
    short: 'Use words', chapter: 'concept', title: 'Words about using the model',
    body: [
      `<p><b>Training</b> changes the weights so the model's guesses get better. The glossary says a pretrained model is trained on data first, and that pretraining methods use a goal which "can be ${say('nextWord')}". <b>Inference</b> is using the model afterwards: "${say('inference')}"</p>`,
      `<p>In inference, the model takes in a <b>prompt</b> (the tokens you give it) and then writes one new token at a time. A <b>batch</b> is several requests handled together.</p>`,
      `<p>Two words measure speed. <b>Latency</b> is how long one request waits: ${raw(FORMULA.latency)}. <b>Throughput</b> is how much the engine produces: ${raw(FORMULA.tput)}. With round numbers of ours, ${TOY.tokens} tokens at ${TOY.ms} ms each, latency is ${sec(s.latencyS)} and throughput is ${s.tps.toFixed(1)} tokens per second for that request.</p>`,
      `<p>Now run ${TOY.batch} such requests together. If a step still took ${TOY.ms} ms, the engine would make ${fmtInt(s.tpsBatch)} tokens per second while each request waits the same ${sec(s.latencyS)}. Real steps get slower as the batch grows, so this is an upper bound; our arithmetic, not a measurement.</p>`,
    ],
    callout: { kind: 'insight', text: 'Latency is one request waiting. Throughput is the whole engine producing. A change can help one and hurt the other.' },
    changes: [['+', 'latency and throughput']], metrics: chips('one request', sec(s.latencyS), `${s.tps.toFixed(1)} tokens/s`),
    scene: () => tableCard('One request, round numbers', [['what', 14, 'start'], ['value', 406, 'end']], [
      ['tokens', String(TOY.tokens)],
      ['ms per token', String(TOY.ms)],
      ['latency', sec(s.latencyS)],
      ['tokens per second', s.tps.toFixed(1)],
    ], 'latency and throughput'),
  },
  {
    short: 'Cost words', chapter: 'concept', title: 'Words about cost',
    body: [
      `<p>A <b>FLOP</b> is one floating-point operation, such as adding or multiplying two decimal numbers. The count of them measures the work a model does (lesson 0.2 counts the work of a matrix multiply).</p>`,
      `<p>A GPU has <b>memory</b> (how many bytes it can hold) and <b>memory bandwidth</b> (how many bytes per second it can move from memory to the chip). The H100 page says ${raw(say('h100Bw'))}; our reading is that the first value belongs to the H100 SXM card.</p>`,
      `<p>A dense model such as Qwen3-8B reads about all of its weights for every new token (our reading, for a single request). Our arithmetic: ${raw(FORMULA.sweep)} = ${fmtGB(M.gb)} ÷ ${H100.bandwidthTBs} TB/s = ${ms2(s.sweepMs)}. So with this setup (one request, weights read once per token, one H100 SXM) a token cannot come faster than about that time. Track 5 builds a fuller floor model with the terms this sum leaves out.</p>`,
      `<p>The <b>KV cache</b> is memory the engine keeps for each running request so earlier tokens are not recomputed at every step (lesson 5.7 sizes it).</p>`,
    ],
    callout: { kind: 'warn', text: 'That sum is a floor from one division, not a measured speed. The real time per token is at or above it.' },
    changes: [['+', FORMULA.sweep]], metrics: chips('one H100 SXM', ms2(s.sweepMs), 'a floor, not a speed'),
    scene: () => tableCard('One division', [['what', 14, 'start'], ['value', 406, 'end']], [
      ['weights', fmtGB(M.gb)],
      ['bandwidth', `${H100.bandwidthTBs} TB/s`],
      ['time to read once', ms2(s.sweepMs)],
    ], 'bytes ÷ bandwidth'),
  },
  {
    short: 'Glossary', chapter: 'concept', title: 'One page of words, and where each is taught',
    body: [
      `<p>Some words come up before the lesson that teaches them. Here they are in one place, with the lesson to open. The plain wording is ours; the lesson numbers come from the course contents.</p>`,
      `<ul>${GLOSSARY.map((g) => `<li><b>${g.word}</b>: ${g.plain} Lesson: ${g.lessons}.</li>`).join('')}</ul>`,
    ],
    callout: { kind: 'tip', text: 'Come back to this page when a word in a later lesson is new to you.' },
    changes: [['+', 'glossary']], metrics: chips('glossary', 'words and lessons', 'where to look'),
    scene: () => tableCard('Word and lesson', [['word', 14, 'start'], ['lesson', 406, 'end']], GLOSSARY.map((g) => [g.word, g.lessons]), 'where each word is taught'),
  },
  {
    short: 'Layout', chapter: 'concept', title: 'How each lesson is laid out',
    body: [
      `<p>A lesson is a row of steps. The first step states a problem, the middle steps explain the idea, and the last one lists what to keep. Below the steps sit five boxes: Run it (the Python cell), Check yourself (the quiz), Use it at work, Go deeper, and Sources.</p>`,
      `<p>Lessons are grouped in tracks. Track 0 is maths and tools; Track 5 is about serving models. A lesson may use an idea from another lesson. When it does, it re-explains the idea in a line or two and gives the lesson number, so you can start almost anywhere.</p>`,
      `<p>The next lesson builds the smallest model that guesses the next word (lesson 0.0b).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the steps first, then run the cell, then try the quiz before opening the answers.' },
    changes: [['+', 'steps, cell, quiz, sources']], metrics: chips('every lesson', 'steps first', 'cell, quiz, sources'),
    scene: () => textCard('A lesson, top to bottom', ['steps: problem, ideas, what to keep', 'Run it: the Python cell', 'Check yourself: the quiz', 'Use it at work, Go deeper, Sources'], 'the shape of a lesson'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry away',
    body: [
      `<p>Keep these. The cells run ${EXPR.python} in your browser through ${EXPR.pyodide}, or the same file on your computer. Seeded numbers repeat exactly. Qwen3-8B's BF16 weights are ${fmtGB(M.gb)}, which is ${fmtGiB(M.gib)} in the other unit. One pass over them at ${H100.bandwidthTBs} TB/s takes ${ms2(s.sweepMs)}.</p>`,
      `<p>Read every number with its label (published, our arithmetic, our reading, round numbers) and its setup.</p>`,
      `<p>Next: what is a language model? (lesson 0.0b).</p>`,
    ],
    callout: { kind: 'tip', text: 'When a number looks odd, check its unit and its setup before you doubt the maths.' },
    changes: [['+', 'cells, seeds, units, labels']], metrics: chips('cells', 'seeds', 'units and labels'),
    scene: () => textCard('Before you start, in four lines', ['cells: Python in the page, standard library', 'seeds: same seed, same numbers', 'weights: parameters × bytes per number', 'labels: published, our arithmetic, our reading'], 'ready to start'),
  },
];

export const lesson = {
  id: 't0-before-you-start', number: '0.0', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Before you start',
  summary: 'What you need to follow the course (a browser), how the Python code cells run in the page and on your own computer, how seeded numbers repeat, how big Qwen3-8B is in GB and GiB, and what the common words mean.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.0b What is a language model?', nextHref: '#/0.0b/1',
  metrics: [{ key: 'where', label: 'Topic' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How a code cell runs, in the page and on your computer', step: 2 },
    { text: 'Why seeded numbers repeat exactly', step: 4 },
    { text: 'How big Qwen3-8B is in GB and GiB, and whether it fits', step: 6 },
    { text: 'The common words: token, inference, latency, FLOP', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-before-you-start.py', import.meta.url), 'Make seeded numbers, roll a die from them, and work out how many bytes the weights of Qwen3-8B take in GB and GiB. Change the seed or the format and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-before-you-start/math.js'),
  },
};
