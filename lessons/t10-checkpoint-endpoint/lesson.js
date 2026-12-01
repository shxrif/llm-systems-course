// Lesson 10.5: from checkpoint to endpoint. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-checkpoint-endpoint.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, REPO, QW, HEADER5, GEN, SAMPLING, CARD, TOY, INDEX_TOTAL, WEIGHT_NAMES, SHARD_CAP, SAVE_DEFAULT_GB, LINK_GBIT,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtGB, fmtMB, fmtKB, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (part, size, proof) => ({ part: metric(part, 'which part'), size: metric(size, 'how big'), proof: metric(proof, 'how you check') });
const rowsOf = ['first', 'second', 'third', 'fourth', 'last'];

const steps = [
  {
    short: 'The hand-off', chapter: 'problem', title: 'Training is done. What do you hand over?',
    body: [
      `<p>A training run ends with tensors in memory. A teammate, a server, or you in a month now has to load the model, know what it may be used for, and get the same weights every time. Packaging, versioning and documenting are the jobs between a finished run and an <b>endpoint</b> (an address that takes requests and returns the model's output).</p>`,
      `<p>We study one real public repo, ${raw(REPO.id)} on the Hugging Face Hub, pinned at one commit. The Hub keeps each model in a git repository (a folder with the full history of its changes). The Hub docs say of this: "${say('hubGit')}" At that commit the repo holds ${s.files} files and ${fmtGB(s.repo)}. The weights are ${pct(s.weightShare)} of the bytes. The rest is what explains and configures them.</p>`,
      `<p>Later we write and check a small model of our own, a toy, to see what a release check finds. Nothing here ran on a GPU. Sizes are from the Hub's file listing; arithmetic is ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'A shareable model is a folder: weights, settings to rebuild it, a tokenizer and a written card.' },
    changes: [['+', 'one pinned repo to study']], metrics: chips('a repo folder', fmtGB(s.repo), `${s.files} files`),
    scene: () => barsCard('Bytes in the repo', [
      { label: 'weights', v: s.kinds.weights, text: fmtGB(s.kinds.weights), color: COL.own },
      { label: 'tokenizer', v: s.kinds.tokenizer, text: fmtMB(s.kinds.tokenizer), color: COL.mixed },
      { label: 'the rest', v: s.rest, text: fmtKB(s.rest), color: COL.hit },
    ], 'mostly weights'),
  },
  {
    short: 'The files', chapter: 'concept', title: 'What is in the folder',
    body: [
      `<p>By job, the files fall into four groups (our reading of the listing). <b>Weights</b>: the shard files and the index that says which shard holds which tensor. <b>Rebuild settings</b>: ${raw('config.json')} (layer count, widths, vocabulary size) and ${raw('generation_config.json')} (default sampling settings). <b>Tokenizer</b> files, which turn text into token numbers (lesson 2.1). <b>Documents</b>: ${raw('README.md')}, which is the model card, and ${raw('LICENSE')}. The file ${raw('.gitattributes')} is git housekeeping.</p>`,
      `<p>${raw('config.json')} fixes the shape of the network: ${QW.layers} layers, hidden width ${fmtInt(QW.hidden)}, vocabulary ${fmtInt(QW.vocab)}. A server reads it before it reads a single weight, so (our reading) a wrong config gives a model that fails to load or loads with the wrong shape.</p>`,
      `<p>The rule that follows: anything a loader or a user needs must sit in the repo. A setting that lives only in a chat message or a notebook is lost when that person leaves.</p>`,
    ],
    callout: { kind: 'tip', text: 'If a loader needs it, it belongs in the repo, next to the weights.' },
    changes: [['+', 'four groups of files']], metrics: chips('all files', `${fmtMB(s.kinds.tokenizer)} of tokenizer`, 'read the listing'),
    scene: () => tableCard('Files by job', [['job', 14, 'start'], ['bytes', 406, 'end']], [
      ['weights', fmtGB(s.kinds.weights)],
      ['tokenizer', fmtMB(s.kinds.tokenizer)],
      ['config and index', fmtKB(s.cfgIdx)],
      ['card and license', fmtKB(s.kinds.docs)],
    ], 'four jobs', 0),
  },
  {
    short: 'Safetensors', chapter: 'concept', title: 'Weights in a file that holds no code',
    body: [
      `<p>The weights sit in <b>safetensors</b> files. The README of that format gives the layout: "${say('fmtN')}", then "${say('fmtJson')}", then the raw numbers. The header lists each tensor's name, type, shape and byte range: "${say('fmtOffsets')}".</p>`,
      `<p>A real one: the last shard of Qwen3-8B. We fetched its first bytes only (a range request; no weights). They hold N = ${HEADER5.n}, then ${HEADER5.n} bytes of header that name one tensor, ${raw('lm_head.weight')}, type BF16, shape ${fmtInt(QW.vocab)} by ${fmtInt(QW.hidden)}, bytes zero to ${fmtInt(s.head.data)}. File size: ${EXPR.head}. That is the size the Hub lists for the file.</p>`,
      `<p>Why not the older pickle format that PyTorch used by default? The safetensors README lists "${say('pickleUnsafe')}" and the Hub's docs say why, in one line about pickle: "${say('pickleHub')}". A safetensors file is a header and numbers, so (our reading) loading it does not run anyone's code. It also forbids gaps: "${say('fmtHoles')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Header first, numbers after: you can read every tensor\'s shape and size without loading the data.' },
    changes: [['+', 'safetensors, not pickle']], metrics: chips('each shard file', `${HEADER5.n} byte header here`, 'read the header'),
    scene: () => tableCard('Header of the last shard', [['field', 14, 'start'], ['value', 406, 'end']], [
      ['tensor', 'lm_head.weight'],
      ['type', 'BF16'],
      ['shape', `${fmtInt(QW.vocab)} × ${fmtInt(QW.hidden)}`],
      ['data bytes', fmtInt(s.head.data)],
      ['header bytes', String(HEADER5.n)],
    ], 'read before you load'),
  },
  {
    short: 'Size', chapter: 'concept', title: 'Does the size add up?',
    body: [
      `<p>A checkpoint's size follows from its shapes: ${FORMULA.size}. From ${raw('config.json')} we count every tensor of Qwen3-8B (${fmtInt(s.tensors)} of them). Our arithmetic: ${EXPR.size}. The index file's total_size is ${fmtInt(INDEX_TOTAL)}, the same number. The card rounds the count: "${say('cardParams')}".</p>`,
      `<p>BF16 (brain float, a compact number format) takes ${QW.dtypeBytes} bytes per value (lesson 0.7). The same weights in FP32 (the older, wider full-precision format) would take ${fmtGB(s.fp32)}. A size off by exactly such a factor means the wrong type was saved, which is a cheap mistake to catch before upload.</p>`,
      `<p>One more line in ${raw('config.json')}: tie_word_embeddings is false. Tied means the output matrix reuses the input embedding matrix; here it does not, so ${raw('lm_head.weight')} is its own copy of ${fmtInt(s.embedParams)} numbers, ${fmtInt(s.lm)} bytes, ${pct(s.lmShare)} of the weights. Our arithmetic: that is exactly the size of the last shard's data.</p>`,
    ],
    callout: { kind: 'tip', text: 'Before upload: parameters times bytes per value must equal the index total.' },
    changes: [['+', 'a size check you can run']], metrics: chips('index file', `${fmtGB(s.bytes)} in BF16`, 'params × bytes'),
    scene: () => tableCard('Qwen3-8B from config.json', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['parameters', fmtInt(s.params)],
      ['bytes per value (BF16)', String(QW.dtypeBytes)],
      ['bytes', fmtInt(s.bytes)],
      ['index total_size', fmtInt(INDEX_TOTAL)],
    ], 'it adds up', 3),
  },
  {
    short: 'Shards', chapter: 'concept', title: 'Shards and the index',
    body: [
      `<p>A single ${fmtGB(s.weights)} file is awkward to move, so the weights are cut into <b>shards</b>: several files, each holding whole tensors. Transformers' docs say save_pretrained "${say('shardIndex')}" Also: "${say('shardTotal')}" The gain at load time, in the docs' words: "${say('shardLoad')}"</p>`,
      `<p>The cut size is a choice. The Transformers v5.24.1 docs say save_pretrained "${say('shardDefault')}" Qwen3-8B holds only ${fmtGB(s.bytes)}, under that ${SAVE_DEFAULT_GB} GB line, yet it is cut into ${s.plan.length} files, each under ${fmtInt(SHARD_CAP)} bytes. So its authors chose a smaller cut than that default.</p>`,
      `<p>We tried to reproduce the real cut (our reading, checked against the real index). Walk through the tensors in the model's own order, add each to the current shard, and start a new shard when the next tensor would pass ${EXPR.shard}. All ${fmtInt(WEIGHT_NAMES)} tensors land in the same shard as in the real index, and the data sizes match the real files once each file's header is added (inferred headers: ${fmtInt(s.headerMin)} to ${fmtInt(s.headerMax)} bytes). We did not find the setting Qwen's authors used; this cap is our fit.</p>`,
    ],
    callout: { kind: 'insight', text: 'Shards are cut by size; the index file is the map from tensor name to shard.' },
    changes: [['+', 'an index with a weight map']], metrics: chips('weights', `${s.plan.length} shards`, `${fmtInt(WEIGHT_NAMES)} names in the map`),
    scene: () => barsCard('Data per shard (our fit)', s.plan.map((p, i) => ({ label: rowsOf[i], v: p.data, text: fmtGB(p.data), color: i === s.plan.length - 1 ? COL.mixed : COL.own })), 'cut by size'),
  },
  {
    short: 'Versions', chapter: 'concept', title: 'A version is a commit',
    body: [
      `<p>Each change to a Hub repo is a <b>commit</b>: a saved state of all files, named by a long id, the <b>commit hash</b>. The huggingface_hub docs say you can fetch files "${say('revParam')}" A branch such as main is a name that moves whenever someone pushes. A commit hash does not move. The docs add: "${say('fullHash')}"</p>`,
      `<p>The commit we pinned is ${raw(REPO.commit)} (${s.hashLen} characters). vLLM takes the same value in ${raw(CMD.revision)}, which it describes as: "${say('vllmRevision')}" Started from a branch name, two servers a week apart can load different weights. Started from the hash, they cannot. The cache docs say what a repeat download still costs: "${say('cacheResolve')}" So that call is where a moving name turns into a fixed hash (our reading).</p>`,
      `<p>Files have ids too. Git names a file's content with ${raw(CMD.gitBlob)}. Our Python cell computes it for ${raw('generation_config.json')} and gets ${raw(GEN.blob)}, the id the Hub lists for that file.</p>`,
    ],
    callout: { kind: 'warn', text: 'A branch name is not a version. Give servers and jobs the full commit hash.' },
    changes: [['~', 'name the commit, not the branch']], metrics: chips('revision', `${s.hashLen} characters`, 'full hash only'),
    scene: () => textCard('Which version do you get?', [
      'a branch: whatever was pushed last',
      'a tag: a name, valid while nobody moves it',
      'a commit hash: one fixed state of every file',
      'servers and jobs should use the hash',
    ], 'pin the hash'),
  },
  {
    short: 'The card', chapter: 'concept', title: 'The model card',
    body: [
      `<p>The card is the repo's README. The Hub docs: "${say('cardIs')}" and "${say('cardWhy')}" Its top is a block of metadata (a short machine-readable list, in YAML): "${say('cardYaml')}" Qwen3-8B's block holds ${code('cardLicense')} among other fields, and the Hub uses such fields to show the license and to filter search.</p>`,
      `<p>The docs say the card should describe the model, "${say('cardShould')}", the training settings, the datasets and the evaluation results. Our search of Qwen3-8B's saved card finds none of the words limitation, bias, dataset or training data; it sends readers to a blog, a GitHub page and other docs for more. That is a gap in documentation, not a fault in the weights.</p>`,
      `<p>Card and config can also seem to disagree. The card's overview says "${say('cardNative')}" while ${raw('config.json')} sets max_position_embeddings to ${fmtInt(QW.maxPos)}. The card explains the gap, but far down, in its section on long texts: "${say('cardCtx')}". Our arithmetic: ${fmtInt(QW.maxPos - s.ctxGap)} plus ${fmtInt(s.ctxGap)} is ${fmtInt(QW.maxPos)}. Servers read the config; people read the top of the card. Put such a reason where the reader meets the number.</p>`,
    ],
    callout: { kind: 'insight', text: 'The card belongs to the release: license, limits, tested settings, minimum library version.' },
    changes: [['+', 'a card with metadata and limits']], metrics: chips('README.md', 'one file', 'compare with config'),
    scene: () => tableCard('Card against config', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['parameters, card', CARD.params],
      ['parameters, our count', fmtInt(s.params)],
      ['context, card top', CARD.native],
      ['context, config', fmtInt(QW.maxPos)],
    ], 'check both files'),
  },
  {
    short: 'Licences', chapter: 'concept', title: 'A licence check before you share',
    body: [
      `<p>A model repo can carry more than one set of terms. Three are easy to mix up. The <b>model licence</b> covers the weights. The <b>code licence</b> covers the programs around them (loading, training, serving). The <b>data terms</b> cover the text or images the model learned from, and what you may add. A licence is a written permission with conditions. Each can differ, and each needs its own look.</p>`,
      `<p>Qwen3-8B's card metadata names ${code('cardLicense')}. Our reading: that is the model licence the authors declare for this repo. Our search of the saved card finds no section on the terms of the training data, so the card alone does not answer that question. Your own fine-tune adds a third layer: your data and its terms.</p>`,
      `<p>Two phrases are often used as if they meant the same. <b>Open weights</b> means the weight files can be downloaded. <b>Open source</b> has a written definition from the Open Source Initiative (OSI, a non-profit that keeps the Open Source Definition). Its AI definition says: "${say('osiFreedoms')}" use, study, modify and share. It adds: "${say('osiPrecondition')}"</p>`,
      `<p>For a machine-learning system it lists what that form holds: "${say('osiElements')}" The elements are data information, code and parameters. About weights it says they "${say('osiWeights')}" It also says it "${say('osiMechanism')}" So, by that text, a repo that offers weights alone is open weights; whether it is open source depends on the rest being shared. We do not judge any real model against it here.</p>`,
      `<p>This is a checklist, not legal advice. For a release, find the licence text for the weights, for the code and for the data, read the conditions, and write each in the card. If a condition is unclear, ask someone qualified before you share.</p>`,
    ],
    callout: { kind: 'warn', text: 'Open weights is not the same as open source. Check model, code and data terms one by one.' },
    changes: [['+', 'a licence line for model, code and data']], metrics: chips('licences', 'three kinds', 'read each text'),
    scene: () => textCard('Licence check', [
      'model licence: the weights',
      'code licence: loading, training, serving',
      'data terms: what it learned from, what you add',
      'open weights is not open source',
    ], 'three texts, three lines'),
  },
  {
    short: 'Defaults', chapter: 'concept', title: 'Sampling defaults travel with the weights',
    body: [
      `<p>${raw('generation_config.json')} holds default sampling settings: temperature ${SAMPLING.think.temperature}, top-p ${SAMPLING.think.topP}, top-k ${SAMPLING.think.topK} (what these do: lesson 0.5). vLLM's model config describes its generation_config setting: it defaults to "auto", and then, in its words, "${say('vllmGenPath')}". A docstring in the same file lists the defaults as "${say('vllmGenAuto')}". Our reading: a request that sets no sampling fields gets these values. To ignore the file, start the server with ${raw(CMD.genCfg)}: "${say('vllmGenVllm')}"</p>`,
      `<p>The card gives two recipes. Thinking mode: "${say('cardThink')}" Non-thinking mode: "${say('cardPlain')}" The shipped file holds the first set only. So a service that turns thinking off and sends no sampling fields runs with the thinking-mode values (our reading), not with the card's advice for that mode.</p>`,
    ],
    callout: { kind: 'warn', text: 'Defaults in the repo become your endpoint\'s defaults. Set the ones you tested, and say so in the card.' },
    changes: [['~', 'defaults are part of the release']], metrics: chips('generation_config.json', 'read by the server', 'send a bare request'),
    scene: () => tableCard('Sampling settings, model card', [['setting', 14, 'start'], ['thinking', 290, 'end'], ['no thinking', 406, 'end']], [
      ['temperature', String(SAMPLING.think.temperature), String(SAMPLING.plain.temperature)],
      ['top-p', String(SAMPLING.think.topP), String(SAMPLING.plain.topP)],
      ['top-k', String(SAMPLING.think.topK), String(SAMPLING.plain.topK)],
    ], 'two sets, one file'),
  },
  {
    short: 'A toy release', chapter: 'concept', title: 'Package your own, then check it',
    body: [
      `<p>Your fine-tune is not Qwen3-8B, so we use a toy to see the checks. It has ${TOY.tensors.length} tensors of ${TOY.dtype} (${TOY.bytes} bytes per value) with seeded random values, cut into ${t.shards} shards under a cap of ${fmtInt(TOY.cap)} bytes and written as real safetensors bytes: ${FORMULA.header}. File sizes: ${t.files.map((f) => fmtInt(f.bytes)).join(', ')} bytes. Total in the index: ${fmtInt(t.total)}.</p>`,
      `<p>The format does not check the values: "${say('fmtNan')}" So our checker adds what it leaves out: sizes equal shape times bytes, no holes, no NaN or infinity, every tensor in the index and in the right file, and the index total equal to the data. We then damage the repo ${t.runs.length - 1} ways, one at a time, and the checker names the problem each time (Python cell, same numbers).</p>`,
      `<p>The point is the habit, not these checks. Run them on the files you will upload, after saving, not on the objects in memory: bugs in saving only show up in the saved files.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the saved files, the way a user will load them.' },
    changes: [['+', 'a release checker']], metrics: chips('before upload', `${t.shards} toy shards`, `${s.faults} of ${t.runs.length - 1} faults found`),
    scene: () => tableCard('Toy repo checked (our run)', [['repo state', 14, 'start'], ['problems', 406, 'end']], t.runs.map((r) => [r.label, String(r.found.length)]), 'each fault found'),
  },
  {
    short: 'Endpoint', chapter: 'concept', title: 'From repo to endpoint',
    body: [
      `<p>An endpoint is a server started on that repo. With vLLM it is one command: ${raw(CMD.serve)}. The ${raw(CMD.revision)} value is the pinned hash. The ${raw(CMD.served)} value is the name clients send in requests; without it, vLLM's text says "${say('vllmServed')}" A fixed name lets you change the repo behind it without editing clients (our reading).</p>`,
      `<p>Some repos ship Python files that the loader runs. vLLM's flag reads: "${say('vllmTrust')}" It defaults to ${code('vllmTrustOff')}. The Qwen3-8B card's quickstart loads the model without that flag. Leave it off unless you have read the files.</p>`,
      `<p>One cost to plan for, our arithmetic and not a measurement: the repo is ${fmtGB(s.repo)}; at an assumed link of ${LINK_GBIT} gigabit per second, a fresh machine needs about ${fmtInt(s.dlS)} s to fetch it before the first request. A local cache avoids repeating that on the same machine.</p>`,
    ],
    callout: { kind: 'tip', text: 'Start from the pinned revision with a fixed served name; leave remote code off.' },
    changes: [['+', 'a pinned, named endpoint']], metrics: chips('the server', `${fmtInt(s.dlS)} s to fetch`, 'ask for the model list'),
    scene: () => textCard('One command, four decisions', [
      'revision: the exact commit',
      'served name: what clients send',
      'remote code: off unless you read it',
      'defaults: the repo\'s file, or vLLM\'s',
    ], 'serve a pinned repo'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The release checklist',
    body: [
      `<p>Before you hand the model over. The weights are in safetensors, cut into shards, with the index. Parameters times bytes per value equals the index total. A checker finds no problem in the saved files. The tokenizer, the config and the generation settings are in the repo. The card names the licence of the model, the code and the data, the base model, the limits, the settings you tested and the minimum library version. A tag or commit is released, and servers start from its full hash.</p>`,
      `<p>Not covered here: where the weights came from, quantized copies of them, and security scans beyond the file format. Next: how embedding models are trained and how vector search works (lesson 10.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Release the folder, not just the weights: files, hash, card and settings together.' },
    changes: [['+', 'one checklist for a release']], metrics: chips('the whole repo', `${s.files} files here`, 'checker, hash, card'),
    scene: () => textCard('Release checklist', [
      'safetensors shards and an index',
      'size equals parameters times bytes',
      'checker clean on the saved files',
      'tokenizer, config, generation settings',
      'card: license, limits, tested settings',
      'servers start from the full commit hash',
    ], 'before you share'),
  },
];

export const lesson = {
  id: 't10-checkpoint-endpoint', number: '10.5', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'From checkpoint to endpoint',
  summary: `How to package, version and document a model so that others can load the same one every time, shown on the public Qwen3-8B repo and a small toy that we write and check ourselves.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.6 Embeddings and retrieval', nextHref: '#/10.6/1',
  metrics: [{ key: 'part', label: 'Part' }, { key: 'size', label: 'Size' }, { key: 'proof', label: 'Check' }],
  legend: [],
  goals: [
    { text: 'What a model repo holds, and why', step: 2 },
    { text: 'How a safetensors file and its index work', step: 3 },
    { text: 'Why a version is a commit hash', step: 6 },
    { text: 'What to check before you upload', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-checkpoint-endpoint.py', import.meta.url), 'Qwen3-8B size from its config, the shard cut, a real safetensors header, a git file id, and the release checker on a toy repo. Change the cap or add a fault and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-checkpoint-endpoint/math.js'),
  },
};
