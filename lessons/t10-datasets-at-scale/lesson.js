// Lesson 10.2: datasets at scale. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-datasets-at-scale.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CORPUS, COURSE, HUB, SHARD_GB, READERS, TOY, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, times, f1, f2, tb,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const two = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'Too big', chapter: 'problem', title: 'The corpus is bigger than the disk',
    body: [
      `<p>Lesson 2.18 cleaned a web crawl. The FineWeb paper describes its result as a "${say('fineweb')}" Before a model can learn from it, something has to hand it to the GPUs, in a sensible order, without losing track of where it is. That is the job of the data pipeline.</p>`,
      `<p>We size one concrete case: the ${CORPUS.tokens / 1e12} trillion tokens of FineWeb, tokenized with the Qwen3-8B vocabulary, read by ${READERS.gpus} GPUs. Four questions follow. How many bytes is it? How do you cut it up? How do you mix it when it is stored in order? How do you resume after a crash, and say afterwards which data a model saw?</p>`,
      `<p>What we measure here is a toy, seeded and run on this page. Published numbers (the Hugging Face course, the Hub limits) are named with their source. Nobody ran this corpus on a cluster here.</p>`,
    ],
    callout: { kind: 'insight', text: 'The hard parts are order, resuming and naming the version, more than raw read speed.' },
    changes: [['+', 'a corpus that does not fit one disk']], metrics: chips('data loader', 'order, state, version', `${tb(s.tbQ)} to feed`),
    scene: () => tableCard('Our running example', two, [
      ['corpus', `${CORPUS.tokens / 1e12} trillion tokens`],
      ['tokenizer', 'Qwen3-8B'],
      ['stored size', tb(s.tbQ)],
      ['readers', `${READERS.gpus} GPUs × ${READERS.workers} workers`],
    ], 'bigger than one disk'),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'How many bytes is a token?',
    body: [
      `<p>A tokenized corpus stores one integer per token: its id. The id must fit in the stored width. Two bytes hold ${fmtInt(CORPUS.twoByteIds)} different ids. Llama-2's config says ${code('llamaVocab')}, so two bytes are enough. Qwen3-8B's says ${code('qwenVocab')}, which is ${times(s.vocabX)} the two-byte range, so each id takes ${s.bq} bytes.</p>`,
      `<p>Our arithmetic (${FORMULA.bytes}): ${EXPR.size} = ${tb(s.tbQ)}. With a two-byte vocabulary the same corpus would be ${tb(s.tbL)}. The tokenizer choice (lesson 2.1) changes the storage bill before any training starts.</p>`,
      `<p>We assume the corpus is stored as token ids, because tokenizing again every epoch (one full pass over the data) repeats work (our reading, not a measured claim).</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.bytes}; the width follows the vocabulary size.` },
    changes: [['+', `${tb(s.tbQ)} of token ids`]], metrics: chips('tokenizer', `${s.bq} bytes per id`, tb(s.tbQ)),
    scene: () => barsCard('The same corpus, two vocabularies', [
      { label: 'Qwen3-8B', v: s.tbQ, text: tb(s.tbQ), color: COL.changed },
      { label: 'Llama-2', v: s.tbL, text: tb(s.tbL), color: COL.hit },
    ], 'width follows vocabulary'),
  },
  {
    short: 'Memory map', chapter: 'concept', title: 'Memory-mapping: bigger than RAM, not bigger than disk',
    body: [
      `<p>Hugging Face Datasets (version ${VERSION}) stores a dataset as an Arrow file on disk and maps it into memory. The course puts the benefit this way: "${say('mmapShare')}"</p>`,
      `<p>The course's own run (PubMed Abstracts, one part of the Pile; the author's machine, which the chapter does not name): a dataset of ${fmtInt(COURSE.rows)} rows, ${fmtInt(COURSE.bytes)} bytes on disk (${f2(s.course.gib)} in the powers-of-two units the chapter divides by), and a process that reported "${say('courseRam')}". The chapter warns that this figure "${say('rssCaveat')}", so it overstates the data's share.</p>`,
      `<p>Speed in the same run: "${say('courseSpeed')}" That is one process making one pass, about ${f1(s.course.mbs)} MB/s in decimal units (our arithmetic). At that pace one process would need about ${f1(s.course.hours)} hours for ${tb(s.tbQ)}. It is a rough guide, not a limit: the rows were text, and many readers run at once.</p>`,
      `<p>The catch is the disk. A memory map needs the file on a local disk. The same chapter says that downloading the Pile in full means "${say('pile')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Memory-mapping solves "bigger than RAM". It does not solve "bigger than disk".' },
    changes: [['+', 'data stays on disk, pages load on demand']], metrics: chips('local disk', `${f1(s.course.mbs)} MB/s`, 'no copy in RAM'),
    scene: () => tableCard('One run in the HF course', two, [
      ['rows', fmtInt(COURSE.rows)],
      ['bytes on disk', fmtInt(COURSE.bytes)],
      ['process memory (MB)', f2(COURSE.rssMB)],
      ['one pass (seconds)', f1(COURSE.secs)],
    ], 'author\'s run, one machine'),
  },
  {
    short: 'Streaming', chapter: 'concept', title: 'Streaming: read in order, hold nothing',
    body: [
      `<p>When the data does not fit on disk, the library can stream it. ${raw(CMD.stream)} returns an <b>iterable dataset</b>, one you can only walk through from the start. It fetches a bit, hands it over, and forgets it. There is no random access to row <i>n</i>, but also no download of the whole thing.</p>`,
      `<p>Why accept that loss? Reads in order are cheap. The WebDataset README says its design "${say('wdSeq')}" and gives a figure for local drives, quoted as written: ${code('wdRandom')} (the authors' figure, with no setup given; not ours). The Datasets docs show the other side: once a regular dataset is shuffled it carries an index map, and the docs warn: ${code('indices')} (the same passage says the cause is that rows are no longer read in contiguous chunks). Our reading: shuffling a mapped dataset turns tidy reads into jumps.</p>`,
      `<p>So streaming trades random access for sequential reads. To still get a good mix you need two things the next steps cover: many shards, and a shuffle that works while reading.</p>`,
    ],
    callout: { kind: 'insight', text: 'Streaming gives up "give me row n" in exchange for fast reads in order.' },
    changes: [['+', 'one pass in order, nothing held']], metrics: chips('network or disk', 'no row n', 'any corpus size'),
    scene: () => textCard('Two ways to read', [
      'map-style: any row, needs the file local',
      'iterable: next row only, can stream',
      'iterable reads are in order, so cheap',
      'mixing must happen while reading',
    ], 'give up random access'),
  },
  {
    short: 'Shards', chapter: 'concept', title: 'Shards: the unit you split, assign and count',
    body: [
      `<p>A <b>shard</b> is one file of the dataset. It is the unit for everything: a loader worker reads whole shards, a shuffle reorders shards, a checkpoint remembers the shard it was on. For large media sets the Hub's guide says to "${say('hubTar')}".</p>`,
      `<p>Our arithmetic (${FORMULA.shards}): ${EXPR.shards} = ${fmtInt(s.nBig)} shards, or ${fmtInt(s.nSmall)} at ${SHARD_GB.small} GB. The Hub's table of recommendations gives two lines that matter here, copied as written: ${code('hubFiles')}; and ${code('hubFolder')}. So ${fmtInt(s.nBig)} shards fit in ${s.foldersBig} folders of at most ${fmtInt(HUB.folder)}; ${fmtInt(s.nSmall)} small ones need ${s.foldersSmall} folders and use ${pct(s.nSmall / HUB.files, 0)} of the file budget.</p>`,
      `<p>Readers split the shards between them. The docs' example comment: "${say('workers')}" With ${READERS.gpus} GPUs and ${READERS.workers} workers each, our ${s.readers} readers get ${fmtInt(s.perReader.lo)} shards each. With ${READERS.many} readers, ${EXPR.split} does not divide: ${s.many.nHi} readers get ${s.many.hi} shards and the others ${s.many.lo}. WebDataset's authors name the same trap: "${say('wdBalance')}"</p>`,
      `<p>Few big files hurt the other way. With few shards there is nothing to shuffle and some readers sit idle. The docs' advice: "${say('fewFiles')}" ${raw(CMD.reshard)} (for Parquet, a column file format, it cuts along row groups, its built-in blocks of rows). When datasets are interleaved, the count is the smallest of the inputs: ${code('interleave')}. Mixing sources is lesson 2.19.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.shards}, then ${FORMULA.split}, and keep the split even.` },
    changes: [['+', `${fmtInt(s.nBig)} shards of ${SHARD_GB.big} GB`]], metrics: chips('storage layout', `${fmtInt(s.nBig)} files`, `${s.foldersBig} folders`),
    scene: () => tableCard('Cutting the corpus', two, [
      ['corpus', tb(s.tbQ)],
      [`shards at ${SHARD_GB.big} GB`, fmtInt(s.nBig)],
      [`shards at ${SHARD_GB.small} GB`, fmtInt(s.nSmall)],
      [`${READERS.many} readers: shards each`, `${s.many.hi} or ${s.many.lo}`],
    ], 'shards are the unit', 1),
  },
  {
    short: 'Shuffle', chapter: 'concept', title: 'Shuffling data that is stored in order',
    body: [
      `<p>Crawls are written source by source, so a file read in order shows the model one source at a time. A full shuffle needs random access, which streaming gave up. The library's answer, from its docs: "${say('shardsShuffle')}" The buffer works like this: "${say('bufferReplace')}" "${say('bufferDefault')}"</p>`,
      `<p>Our toy shows what that buys. ${fmtInt(s.docs)} examples from ${TOY.sources} sources, ${s.shards} shards, stored in source order. We look at the first ${fmtInt(TOY.window)} examples the model would see: how many sources appear. A fixed seeded random-number recipe (Park-Miller) makes this repeatable (the Python cell prints the same table).</p>`,
      `<p>A buffer of ${fmtInt(TOY.buffer)} alone barely helps: it can only mix what it holds. Shuffling the shard order first helps a lot. Our toy reads the shards one after another into the buffer. The library's docs add a tip: ${code('tenShards')} So the library mixes at least as well as our toy (our reading: the toy is the pessimistic case). A full shuffle, the ideal, reaches every source.</p>`,
      `<p>One trap in the docs: "${say('takeSkip')}" Shuffle first, then split.</p>`,
    ],
    callout: { kind: 'warn', text: 'A shuffle buffer only mixes what it holds. Shuffle the shard order too, and keep many shards.' },
    changes: [['~', 'sources per first window']], metrics: chips('the reader', `buffer of ${fmtInt(TOY.buffer)}`, `${s.mix[2].distinct} of ${TOY.sources} sources`),
    scene: () => barsCard(`Sources in the first ${fmtInt(TOY.window)} (toy)`, s.mix.map((r, i) => ({
      label: ['file order', 'buffer only', 'shard+buffer', 'full shuffle'][i], v: r.distinct, text: `${r.distinct} of ${TOY.sources}`, color: i === 3 ? COL.hit : i === 0 ? COL.changed : COL.mixed,
    })), 'a buffer mixes only what it holds'),
  },
  {
    short: 'Resume', chapter: 'concept', title: 'Saving your place',
    body: [
      `<p>A job on many GPUs will crash. When it restarts from a model checkpoint (lesson 6.14), the data loader must start where it was, or the model sees some examples twice and others never. The docs describe the saved state: the iterable dataset "${say('stateKeeps')}". It is read with ${raw(CMD.state)}. On restart, "${say('resumeSkip')}"</p>`,
      `<p>Our toy follows that. Crash after ${fmtInt(TOY.crashAt)} examples. With no buffer, the reader is at shard ${s.plain.shard}, example ${s.plain.inShard}, exactly where the model is, and nothing is lost: ${fmtInt(s.plain.lost)} of ${fmtInt(s.docs)}. With a buffer of ${fmtInt(TOY.buffer)}, the reader is ahead of the model, at shard ${s.buffered.shard}, example ${s.buffered.inShard}. The ${fmtInt(TOY.buffer)} examples in memory are never replayed: ${fmtInt(s.buffered.lost)} of ${fmtInt(s.docs)}, ${pct(s.lostShare)} of this toy's epoch.</p>`,
      `<p>The docs say the same: "${say('bufferLost')}" Our reading: in a real run the buffer is a small share of the corpus; with these toy sizes it is large. The cost is that some examples miss one epoch. If that matters, record the loss, or keep the buffer small.</p>`,
    ],
    callout: { kind: 'insight', text: 'Save the reader state next to every model checkpoint, and expect a shuffle buffer to be lost.' },
    changes: [['+', 'shard and example position in the checkpoint']], metrics: chips('checkpoint', 'a few numbers', `${fmtInt(s.buffered.lost)} lost with buffer`),
    scene: () => tableCard('Crash after the same number of examples', two, [
      ['no buffer: reader at shard', `${s.plain.shard}`],
      ['no buffer: lost', fmtInt(s.plain.lost)],
      ['buffer: reader at shard', `${s.buffered.shard}`],
      ['buffer: lost', fmtInt(s.buffered.lost)],
    ], 'the buffer is not saved', 3),
  },
  {
    short: 'Versions', chapter: 'concept', title: 'Versioning: which data did this model see?',
    body: [
      `<p>A dataset changes: bad documents are removed, a source is added. If the name stays the same, two runs six months apart read different data. The Hub stores datasets as git repositories, ${code('hubGit')} Under it, the storage layer is "${say('hubXet')}" Pin a version by its commit: the Datasets docs say a revision can be a "${say('hubRev')}". Use ${raw(CMD.rev)}.</p>`,
      `<p>What makes a version cheap is how you cut shards. Our toy gives each of ${s.ver.files} shards a SHA-256 hash (a short fingerprint of the file's bytes) and the list of hashes one id. Edit one example: ${s.ver.changedEdit} hash changes, ${s.ver.survEdit} survive, and the id changes. Insert one example at the front and cut again at the same size: ${s.ver.survFront} of ${s.ver.files} old hashes survive, because every cut point moves. Append a shard of new examples: ${s.ver.survTail} of ${s.ver.files} survive.</p>`,
      `<p>Our reading: write new data as new shards and leave old ones alone, so a version differs from the last by a few files. The Hub gives a limit on history: "${say('hubCommits')}", and its remedy, squashing history: "${say('hubSquash')}" A squash also drops the commit hashes your old runs pinned (our reading), so squash only when nobody needs them. Recording the hash in each run is lesson 10.4.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pin by commit hash, append new shards instead of re-cutting, and write the hash in the run record.' },
    changes: [['+', 'a commit hash per run']], metrics: chips('Hub git repo', 'one hash per shard', `${s.ver.survTail} of ${s.ver.files} kept`),
    scene: () => tableCard('Old shard hashes that survive (toy)', two, [
      ['edit one example', `${s.ver.survEdit} of ${s.ver.files}`],
      ['append a new shard', `${s.ver.survTail} of ${s.ver.files}`],
      ['insert one, then re-cut', `${s.ver.survFront} of ${s.ver.files}`],
    ], 'append, do not re-cut', 1),
  },
  {
    short: 'Formats', chapter: 'concept', title: 'Tar shards and MDS: two other designs',
    body: [
      `<p>WebDataset stores a shard as a tar file. Its README: "${say('wdTar')}". The README says shards are numbered in order in their file names and named with brace notation, so one short string names a whole range of shards.</p>`,
      `<p>MosaicML's streaming library uses its own shard format (MDS) and makes more promises. From its README, as the authors' claims that we did not test: "${say('msOrder')}" And "${say('msResume')}" It can also keep disk use bounded: "${say('msCache')}"</p>`,
      `<p>Our reading: the three libraries agree on the core (many shards, read in order) and differ in what they promise about order. If you need the same order on any number of GPUs, check that promise before relying on a library that does not state it.</p>`,
    ],
    callout: { kind: 'insight', text: 'The libraries differ in what they promise about order and resumption; read the promise you rely on.' },
    changes: [['~', 'format choice, same core idea']], metrics: chips('shard format', 'library choice', 'order promises differ'),
    scene: () => textCard('Three ways to shard', [
      'Parquet or Arrow: the Datasets default',
      'tar files: WebDataset, plain sequential I/O',
      'MDS: MosaicML, order set by the library',
      'all: many shards, read in order',
    ], 'same core, different promises'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to decide, in order',
    body: [
      `<p>Size first: ${FORMULA.bytes} gives ${tb(s.tbQ)} here. Then shard size: ${fmtInt(s.nBig)} shards of ${SHARD_GB.big} GB fit the Hub's file and folder limits. Then readers: make the shard count a multiple of the reader count, or accept an uneven split.</p>`,
      `<p>Then order: shuffle the shard order, keep a buffer, and check the mix of the first examples. Then state: save the reader position with each model checkpoint, and count the buffer as lost. Last, version: pin by commit hash and add shards instead of re-cutting.</p>`,
      `<p>Next: judges and arenas (lesson 10.3), where the question becomes how to score what the model writes.</p>`,
    ],
    callout: { kind: 'tip', text: 'Size, shard, split, shuffle, save state, pin a version: in that order.' },
    changes: [['+', 'six decisions, in order']], metrics: chips('before the first epoch', 'six decisions', 'repeatable data'),
    scene: () => textCard('Datasets at scale', [
      'size: tokens times bytes per id',
      'shard: files per repo, folder limits',
      'split: even across readers',
      'shuffle, save state, pin a version',
    ], 'six decisions'),
  },
];

export const lesson = {
  id: 't10-datasets-at-scale', number: '10.2', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Datasets at scale',
  summary: `How to size, shard, stream, shuffle, resume and version a token corpus that does not fit on one disk, with Hugging Face Datasets ${VERSION} and a small seeded toy.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.3 Judges and arenas', nextHref: '#/10.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How many bytes a token corpus takes', step: 2 },
    { text: 'How shards are cut and split between readers', step: 5 },
    { text: 'Why shuffling needs many shards, and what a resume loses', step: 7 },
    { text: 'How to pin the exact data a model saw', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-datasets-at-scale.py', import.meta.url), 'Sizes the corpus, then runs the toy: shuffle quality, a crash and resume, and shard hashes after an edit, an insert and an append. Change the buffer size or the shard count and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-datasets-at-scale/math.js'),
  },
};
