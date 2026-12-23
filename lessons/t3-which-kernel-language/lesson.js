// Lesson 3.7a: which kernel language? Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-which-kernel-language.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TILES, QWEN, SMS, PREFILL, VERSIONS, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what it asks of you'), c: metric(c, 'what you get') });
const tile = (t) => `${t.bm} × ${t.bn}`;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'A decode step, and a kernel you cannot download',
    body: [
      `<p>A <b>kernel</b> is one function that runs on the GPU, in parallel, on many small workers at once. One model step launches many of them. Some come from vendor libraries such as cuBLAS. Sometimes the one you need does not exist, and someone must write it. This lesson is about the choice of language for that job.</p>`,
      `<p>Engines already mix toolchains. In vLLM ${VERSIONS.vllm} the attention backends folder lists files named <code>triton_attn.py</code>, <code>flash_attn.py</code> and <code>flashinfer.py</code> (our reading of the names: a Triton backend, a FlashAttention backend and a FlashInfer backend). One engine, several ways to write the same operation.</p>`,
      `<p>Our setup, as in the rest of this track: Qwen3-8B in BF16 on one H100 SXM. One decode step has a floor of ${fmtMs(s.plain)} by our model (lesson 5.12). We ask: when do you stay in Triton, and when do teams drop to CuTe, ThunderKittens, TileLang or cuTile? This is a reading lesson. There is no NVIDIA GPU here, so no kernel in this lesson was run.</p>`,
    ],
    callout: { kind: 'insight', text: 'A kernel language is a choice of how much of the GPU you control, and how much you must then get right.' },
    changes: [['+', 'five languages to sort']], metrics: chips('a way to write kernels', 'time to learn', 'a fitting choice'),
    scene: () => textCard('vLLM attention backends folder', [
      'triton_attn.py',
      'flash_attn.py',
      'flashinfer.py',
      'and others',
    ], 'one engine, many toolchains'),
  },
  {
    short: 'Tiles', chapter: 'concept', title: 'All of them think in tiles',
    body: [
      `<p>A <b>tile</b> is a small block of a matrix. A <b>program</b>, in these languages, is one copy of your kernel that handles one tile, and the GPU runs many programs at once. Triton's matmul tutorial says it this way: each program instance computes one block of the output matrix C, of shape ${raw(CMD.tileName)}.</p>`,
      `<p>The names tell the story. The Triton paper is titled "${say('triTitle')}". ThunderKittens' README describes the hardware as ${code('tkTiles')} cuTile's example loads a tile with ${code('ctLoad')}. TileLang is the Tile Language. Helion pitches itself against hand-written Triton: "${say('helWhat')}"</p>`,
      `<p>So the languages do not differ in the idea. They differ in who handles what happens inside the tile, and that is the question of the next steps.</p>`,
    ],
    callout: { kind: 'insight', text: 'Same idea, different amount of control: the tile is the shared unit.' },
    changes: [['+', 'tile and program defined']], metrics: chips('a block of a matrix', 'pick a tile size', 'one program per tile'),
    scene: () => tableCard('How each one names the tile', [['language', 14, 'start'], ['the tile appears as', 406, 'end']], [
      ['Triton', 'a block of the output'],
      ['CuTe', 'layouts of threads, data'],
      ['ThunderKittens', 'tile types in CUDA'],
      ['TileLang', 'a tile program'],
      ['cuTile', 'ct.load of a tile'],
      ['Helion', 'PyTorch over tiles'],
    ], 'tiles everywhere'),
  },
  {
    short: 'Tile count', chapter: 'concept', title: 'The tile you pick sets how many programs there are',
    body: [
      `<p>Take the gate projection of one Qwen3-8B layer: the output has ${fmtInt(QWEN.ffn)} columns, one row per token. ${FORMULA.programs}. A <b>streaming multiprocessor</b> (SM) is one of the GPU's compute blocks. NVIDIA says: "${say('sms')}"</p>`,
      `<p>One token, a ${tile(TILES[1])} tile (one of the tiles in the autotune list of Triton's matmul tutorial): ${EXPR.programs} programs. That is fewer than ${SMS}, so at least ${s.rows[1].idle} SMs have nothing to run. A narrower tile gives more programs: ${s.rows[2].programs} at ${tile(TILES[2])} and ${s.rows[3].programs} at ${tile(TILES[3])} (both are in that list too). Two entries from that list, as the tutorial writes them:${code('mmCfgB')} and ${code('mmCfgA')}.</p>`,
      `<p>With ${fmtInt(PREFILL)} tokens at once, ${EXPR.prefill} programs, about ${s.prefill.rounds} rounds on ${SMS} SMs, ${pct(s.prefill.fill)} of the slots used. Both are our arithmetic, counting one program per SM at a time; a real SM can hold several, but the idle count for one token does not depend on it. We have not timed anything. The point: tile size is a parameter every one of these languages asks you to choose or search for, and it can matter before any clever instruction does.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count the programs against the SMs before you blame the language.' },
    changes: [['~', `${tile(TILES[1])} tile: ${s.rows[1].programs} programs for ${SMS} SMs`]], metrics: chips('programs per layer op', `${s.rows[1].idle} idle SMs`, 'a tile to tune'),
    scene: () => barsCard('SM slots used, one token (ours)', s.rows.map((r) => ({ label: tile(r), v: r.fill, text: pct(r.fill), color: r.fill > 0.9 ? COL.hit : COL.mixed })), 'tile size moves the fill'),
  },
  {
    short: 'Who decides', chapter: 'concept', title: 'Inside the tile: who decides the details?',
    body: [
      `<p>Three things happen inside a tile. <b>Layout</b>: where each number sits across threads, registers and shared memory. <b>Data movement</b>: how tiles get from main memory (HBM) to the chip, for example with the TMA, a copy engine on Hopper. <b>Scheduling</b>: which copies and maths overlap. A <b>warp</b> is a group of threads that run together; fast Hopper kernels give warps different jobs.</p>`,
      `<p>Triton, in the words of Triton's own Gluon tutorial: "${say('gluonDefers')}" Gluon is the same stack with the opposite deal: "${say('gluonExposed')}" CuTe and ThunderKittens sit on the same side as Gluon. TileLang's news list reads "${say('tlWarp')}" so it sits near Triton. Helion goes one step further and searches the settings for you.</p>`,
      `<p>Our reading, from the sources quoted in the next steps: more control gives you the chance to reach the hardware's limit, and the duty to get every detail right. It is a ladder, not a ranking. The table is our summary of the README lines we quote later.</p>`,
    ],
    callout: { kind: 'insight', text: 'Pick how many of layout, copies and scheduling you want to own.' },
    changes: [['+', 'a ladder from compiler to you']], metrics: chips('layout, copies, timing', 'who owns each', 'control vs. effort'),
    scene: () => tableCard('Who handles the details (our reading)', [['language', 14, 'start'], ['mostly', 406, 'end']], [
      ['Helion', 'autotuner over tiles'],
      ['Triton', 'the compiler'],
      ['TileLang', 'the compiler'],
      ['cuTile', 'the compiler (example)'],
      ['Gluon', 'you'],
      ['CuTe', 'you'],
      ['ThunderKittens', 'you, with tile types'],
    ], 'a ladder, not a ranking'),
  },
  {
    short: 'Triton', chapter: 'concept', title: 'Start in Triton',
    body: [
      `<p>Triton's README states the aim: "${say('triAim')}" It lists support for NVIDIA and AMD cards: "${say('triHw')}" (${VERSIONS.triton}). You write Python, marked with ${raw(CMD.triton)}, and the compiler does the rest.</p>`,
      `<p>Why would anyone write a kernel when libraries exist? Triton's matmul tutorial gives the reason: "${say('mmLib')}" and names the need: "${say('mmFused')}" The tutorial's goal is a kernel with "${say('mmPar')}" That is the tutorial's claim; we ran nothing.</p>`,
      `<p>Easier than CUDA does not mean no GPU knowledge. In that tutorial you still choose the tile, and you still work out where each value sits in memory. For a matrix X stored row by row, the address of row i, column j is ${code('mmStride')}. A <b>stride</b> is the distance in memory from one row, or one column, to the next. So you must know which index walks along memory (lesson 3.7).</p>`,
      `<p>Two practical points. vLLM ${VERSIONS.vllm} ships a Triton attention backend (the first step). And Triton's README links third-party puzzles, "${say('triPuzzles')}" That suits a reader without an NVIDIA GPU. Our reading: a memory-bound decode step wants fewer trips to memory (lesson 3.6), and fused kernels like that are what the tutorials teach. We did not measure it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Start in Triton unless you can name what it hides from you and why you need it.' },
    changes: [['+', 'Python, NVIDIA and AMD, open tutorials']], metrics: chips('Python tile language', 'basic GPU ideas', 'fused kernels'),
    scene: () => textCard('Triton, from its own files', [
      'Python, marked @triton.jit',
      'runs on NVIDIA and AMD cards',
      'tutorials for matmul, attention',
      'puzzles run with no GPU',
    ], 'the default start'),
  },
  {
    short: 'Gluon', chapter: 'concept', title: 'Where Triton runs out: Gluon',
    body: [
      `<p>Triton's own Gluon tutorial states the limit plainly: "${say('gluonBeaten')}" Its answer is not a different toolchain: "${say('gluonLow')}" You mark kernels with ${raw(CMD.gluon)}.</p>`,
      `<p>What does it expose? The tutorial on TMA begins: "${say('gluonTma')}" The tutorial file names in ${VERSIONS.triton} include wgmma and warp-specialization: the tensor core instruction and the split of warps into loaders and calculators. (Our reading of the names; we did not read those tutorials.)</p>`,
      `<p>Helion's backend table lists a Gluon backend too, labelled Experimental. Our reading: the first step beyond Triton can be the low level of the same language, on the cards it supports. The tutorial does not give speeds, and neither do we.</p>`,
    ],
    callout: { kind: 'insight', text: 'Gluon trades the compiler\'s choices for yours, inside Triton\'s own toolchain.' },
    changes: [['+', 'the same stack, details exposed']], metrics: chips('low level, same stack', 'GPU knowledge', 'control of copies, MMA'),
    scene: () => textCard('Gluon tutorial topics (file names)', [
      'layouts',
      'async copy',
      'TMA',
      'WGMMA',
      'warp specialization',
    ], 'details become yours'),
  },
  {
    short: 'CuTe', chapter: 'concept', title: 'CuTe: layouts as maths',
    body: [
      `<p>CuTe is part of NVIDIA's CUTLASS library (version ${VERSIONS.cutlass}). Its quickstart describes it as: "${say('cuteWhat')}" It is C++ code. Its requirements read: "${say('cuteReq')}" The quickstart also warns: "${say('cuteKnow')}"</p>`,
      `<p>The idea to carry away is the <b>layout</b>: "${say('cuteLayoutDef')}" In CuTe's words: "${say('cuteLayout')}" We wrote the three layouts below by hand (each is a pair ${raw(CMD.layoutForm)}; the third pair is from CuTe's layout page; the offsets are our arithmetic): ${s.layouts.map((l) => `${l.name} ${raw(l.label)} gives ${l.offsets.join(', ')}`).join('; ')}. The rule: ${FORMULA.offset}.</p>`,
      `<p>The same data, three orders in memory. For the gate weights of Qwen3-8B stored row by row, ${raw(EXPR.rowStep)}: a step to the next row is ${fmtInt(s.rowStep)} apart, along a row ${s.colStep}. CuTe then composes layouts to split a matrix into tiles and hand them to threads.</p>`,
      `<p>There is a Python version, CuTe DSL (CUTLASS Python). Its overview says it writes "${say('cuteDsl')}" and gives this gain: "${say('cuteDslWhy')}" Helion's README marks its CuTe backend Beta, for "${say('helCute')}" We did not check how well CuTe DSL covers Hopper.</p>`,
    ],
    callout: { kind: 'tip', text: 'Learn the layout idea even if you never write CuTe: it is how fast kernels talk about data.' },
    changes: [['+', 'layout = shape and stride']], metrics: chips('C++ templates/Python', 'C++ and CUDA skill', 'most control, NVIDIA'),
    scene: () => tableCard('Offsets of eight elements (ours)', [['layout', 14, 'start'], ['offsets', 406, 'end']], s.layouts.map((l) => [`${l.name} ${l.label}`, l.offsets.join(' ')]), 'same data, three orders'),
  },
  {
    short: 'ThunderKittens', chapter: 'concept', title: 'ThunderKittens: tile types in CUDA',
    body: [
      `<p>ThunderKittens ${code('tkWhat')} Its stance: "${say('tkEmbed')}" It targets what the card wants: ${code('tkHopper')} It also leaves you in charge: its README's H100 matrix multiply sets register counts by hand for loader warps, for example ${code('tkProducer')} (our reading: the library gives tile types and instruction wrappers; you still design the pipeline).</p>`,
      `<p>Reach: "${say('tkNvidia')}", with a sister project for AMD. Its README's latest release note added Blackwell: "${say('tkBlackwell')}" and the README warns: "${say('tkAmpere')}"</p>`,
      `<p>The case for it comes from Together AI, which says it developed the library with Stanford researchers. Its blog (a vendor's claims, not a test) says: "${say('tgLines')}" That is ${times(s.linesCut)} to ${times(s.linesCutMax)} shorter (our arithmetic). A team member also says: "${say('tgFa3')}" (the cost of hand-written Hopper kernels). Our reading: it fits teams that write many kernels for one NVIDIA generation and want them fast soon after a new card ships.</p>`,
    ],
    callout: { kind: 'warn', text: 'The line counts are the vendor\'s own; we did not write or run a ThunderKittens kernel.' },
    changes: [['+', 'tile types, you write the pipeline']], metrics: chips('CUDA C++ tile library', 'CUDA and warp skill', 'short code (claimed)'),
    scene: () => tableCard('ThunderKittens at a glance', [['item', 14, 'start'], ['README says', 406, 'end']], [
      ['written in', 'CUDA C++'],
      ['Hopper', 'WGMMA and TMA'],
      ['Blackwell', 'supported'],
      ['Ampere', 'not actively'],
      ['AMD cards', 'a sister project'],
    ], 'tiles, in CUDA'),
  },
  {
    short: 'TileLang, Helion', chapter: 'concept', title: 'TileLang and Helion: let the compiler search',
    body: [
      `<p>TileLang (${VERSIONS.tilelang}) is, in its README's words, "${say('tlWhat')}" It uses "${say('tlTvm')}" TVM, a compiler framework. Its news list shows the compiler doing the hard parts: it "${say('tlWarp')}" and it is not only for NVIDIA: its backend table lists "${say('tlAmd')}" and its news lists "${say('tlMetal')}" and "${say('tlAscend')}" Its list also has an entry named "${say('tlMla')}".</p>`,
      `<p>Helion (${VERSIONS.helion}) writes kernels as PyTorch operations over tiles and searches the settings. The cost is stated: "${say('helSpend')}" It sits on several compilers, picked with ${raw(CMD.helion)}: Triton is the default ("${say('helDefault')}"), and the table lists CuTe DSL and Gluon backends as Beta and Experimental.</p>`,
      `<p>Our reading: these two trade peak control for portability and for less hand tuning. We have no run of either and give no speeds.</p>`,
    ],
    callout: { kind: 'insight', text: 'If a compiler can search tile sizes and pipelines for you, hand control is only worth it where it loses.' },
    changes: [['+', 'search instead of hand tuning']], metrics: chips('Python on a compiler', 'tuning time, not skill', 'portability'),
    scene: () => textCard(`Helion backends (${VERSIONS.helion})`, [
      'Triton: default, stable',
      'CuTe DSL: beta',
      'Gluon: experimental',
      'others: Pallas, Metal',
    ], 'one program, many backends'),
  },
  {
    short: 'cuTile', chapter: 'concept', title: 'cuTile: NVIDIA\'s own, and not yet on Hopper',
    body: [
      `<p>cuTile Python (${VERSIONS.cutile}): "${say('ctWhat')}" A kernel is a decorated Python function, marked ${raw(CMD.ctKernel)}, that loads tiles, adds them and stores them (the README's example is a vector add).</p>`,
      `<p>The line that matters for our card: its README says the compiler "${say('ctHopper')}" That is the README of ${VERSIONS.cutile}, read on ${CHECKED}. For an H100 it was not an option then. It may be by the time you read this: look at the README of the version you would install.</p>`,
      `<p>Check the driver as well as the card. The driver is the NVIDIA software on the machine that runs GPU programs. The same README says cuTile's kernels are built on Tile IR, which "${say('ctDriver')}" On a shared or rented machine you may not be able to update it yourself (our reading), so look first: <code>nvidia-smi</code> prints the driver version.</p>`,
      `<p>All of these projects move quickly. The versions we read are pinned in the sources box. Treat each statement here as true of that version only.</p>`,
    ],
    callout: { kind: 'warn', text: 'Check your exact card in the README of the exact version before you plan on a language.' },
    changes: [['~', 'Hopper: later, per the README']], metrics: chips('NVIDIA tile language', 'a newer card, driver', 'a young tool'),
    scene: () => textCard(`cuTile ${VERSIONS.cutile}, README`, [
      'Blackwell: supported',
      'Ampere and Ada: supported',
      'Hopper: later versions',
      'so, not yet for an H100',
    ], 'not yet on H100'),
  },
  {
    short: 'Decision', chapter: 'concept', title: 'Our order of questions for one H100',
    body: [
      `<p>Our reading, built only from the sources above, as questions in order:</p><ol>` +
      `<li><b>Does a library kernel already do it?</b> An engine like vLLM ships several. If it exists, use it.</li>` +
      `<li><b>Is it a new fused operation?</b> Write it in Triton (or Helion, if you want the tile sizes searched).</li>` +
      `<li><b>Is it slow against the card's limit, with a profile to show it?</b> The compiler may be hiding something: try Gluon first, since it is the same stack.</li>` +
      `<li><b>Is it a core kernel for one NVIDIA generation, and will a team keep it?</b> Then CuTe or ThunderKittens give hand control, with the skill cost above.</li>` +
      `<li><b>Is the card not NVIDIA, or very new?</b> Read which languages list it today. Triton and TileLang list AMD; cuTile did not list Hopper.</li></ol>`,
      `<p>For Qwen3-8B decode on one H100: one token is ${s.bound1}-bound on our floor model (reading the weights takes ${times(s.ratio)} longer than the maths), so the work is moving bytes well, and that is the Triton case. Tensor core scheduling matters more once there are enough tokens to be compute-bound, ${s.ridgeTokens} on our floor model. This is our reading; no kernel here was timed.</p>`,
    ],
    callout: { kind: 'insight', text: 'Escalate only when a profile shows what the lower level would fix.' },
    changes: [['+', 'five questions, in order']], metrics: chips('an order to ask in', 'a profile first', 'the cheapest fit'),
    scene: () => textCard('Questions, in order', [
      'a library kernel already?',
      'new fused op: Triton',
      'slow, proven: Gluon',
      'core kernel: CuTe, TK',
      'other card: read the README',
    ], 'stay low, drop when shown'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What this lesson can and cannot tell you',
    body: [
      `<p>What the files support: all six languages work in tiles; they differ in who owns layout, copies and scheduling; Triton has a lower level in Gluon on the same stack; CuTe and ThunderKittens give NVIDIA-specific control at a skill cost; TileLang and Helion lean on compilers; cuTile did not list Hopper in the version we read.</p>`,
      `<p>What they do not support, and we did not do: any speed comparison, any run of any language, any claim that one is "best". The line counts are Together AI's. The tile-count table is our arithmetic. The order of questions is our reading.</p>`,
      `<p>Next: reading a profiler trace, to see where one step's time went (lesson 3.8). That is the evidence the order of questions asks for.</p>`,
    ],
    callout: { kind: 'tip', text: 'Prove the gap with a profile, then pick the lowest level that closes it.' },
    changes: [['+', 'a tile map of the languages']], metrics: chips('six languages', 'a profile first', 'a defensible choice'),
    scene: () => textCard('Kernel languages, in short', [
      'Triton: start here',
      'Gluon: Triton, lower level',
      'CuTe, ThunderKittens: you own it',
      'TileLang, Helion: compiler searches',
      'cuTile: not yet on H100',
    ], 'start high, drop when shown'),
  },
];

export const lesson = {
  id: 't3-which-kernel-language', number: '3.7a', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Which kernel language? Triton, CuTe, ThunderKittens, TileLang, cuTile',
  summary: `When to stay in Triton and when teams drop to CuTe, ThunderKittens, TileLang or cuTile: a reading lesson on tiles, who owns the details, and the order of questions for one H100.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.8 Reading a profiler trace', nextHref: '#/3.8/1',
  metrics: [{ key: 'a', label: 'It is' }, { key: 'b', label: 'Asks of you' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a tile and a program are', step: 2 },
    { text: 'How tile size sets the program count', step: 3 },
    { text: 'Who owns the details in each language', step: 4 },
    { text: 'The order of questions for an H100', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-which-kernel-language.py', import.meta.url), 'A CuTe-style layout (shape and stride to offsets) and the tile-versus-SM count for Qwen3-8B. Change a tile size or a stride and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-which-kernel-language/math.js'),
  },
};
