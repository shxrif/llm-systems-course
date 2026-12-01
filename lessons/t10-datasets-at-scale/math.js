// Lesson 10.2, "Datasets at scale": the single source of truth for every fact and number.
// Facts: saved files under sources/t10-datasets-at-scale/ (README.txt there says how each was saved).
// tests/check-t10-datasets-at-scale.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = '5.2.0';                 // Hugging Face datasets, the docs tag we saved

// ---- the corpus we size: FineWeb's 15 trillion tokens, stored as token ids ---------------------------------------------------
export const CORPUS = { tokens: 15e12, qwenVocab: 151936, llamaVocab: 32000, twoByteIds: 65536 };
export const bytesPerId = (vocab) => (vocab <= CORPUS.twoByteIds ? 2 : 4);      // smallest whole bytes that hold ids 0 .. vocab-1
export const SHARD_GB = { big: 5, small: 1 };                                    // the Hub guide's "1-5GB tar shards"
export const HUB = { files: 100000, folder: 10000, fileGB: 200 };                // Hub storage-limits table: <100k, <10k, <200GB
export const READERS = { gpus: 8, workers: 4, many: 64 };                        // our pick for the example: 8 GPUs with 4 loader workers each; and 64 readers
// The HF course's measurement (the author's machine, one process, one pass; the chapter does not name the machine).
export const COURSE = { rows: 15518009, bytes: 20979437051, rssMB: 5678.33, secs: 64.2, gbps: 0.304, pileGB: 825 };

// ---- the toy: 8 sources, 4 shards each, 250 examples per shard, stored in source order (like a crawl written out in order) --
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = { sources: 8, shardsPer: 4, perShard: 250, buffer: 1000, window: 1000, seed: 7, seed2: 8, crashAt: 3000 };
export const nShards = () => TOY.sources * TOY.shardsPer;
export const nDocs = () => nShards() * TOY.perShard;
export const rng = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };
const sourceOf = (d) => Math.floor(d / (TOY.shardsPer * TOY.perShard));

function shuffled(list, next) {                           // Fisher-Yates
  const a = list.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = next() % (i + 1); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
// IterableDataset.shuffle as the docs describe it: fill a buffer, draw one at random, replace it with the next example.
function bufferShuffle(ids, b, next, stopAfter = Infinity) {
  if (b === 0) { const out = ids.slice(0, stopAfter); return { out, read: out.length, buf: [] }; }
  const buf = ids.slice(0, b), out = []; let read = Math.min(b, ids.length);
  while (buf.length && out.length < stopAfter) {
    const i = next() % buf.length; out.push(buf[i]);
    if (read < ids.length) buf[i] = ids[read++]; else { const last = buf.pop(); if (i < buf.length) buf[i] = last; }
  }
  return { out, read, buf };
}
const shardOrder = (mode, next) => { const o = Array.from({ length: nShards() }, (_, k) => k); return mode === 'shards' ? shuffled(o, next) : o; };
const idsOf = (order) => order.flatMap((k) => Array.from({ length: TOY.perShard }, (_, i) => k * TOY.perShard + i));
export function mixOf(out) {                               // the first `window` examples: how many sources, and the biggest share
  const w = out.slice(0, TOY.window), c = new Array(TOY.sources).fill(0);
  w.forEach((d) => c[sourceOf(d)]++);
  return { distinct: c.filter((x) => x > 0).length, top: Math.max(...c) / w.length };
}
export function shuffleRuns() {
  const rows = [];
  { const next = rng(TOY.seed); rows.push({ label: 'file order', ...mixOf(idsOf(shardOrder('seq', next))) }); }
  { const next = rng(TOY.seed); rows.push({ label: 'buffer only', ...mixOf(bufferShuffle(idsOf(shardOrder('seq', next)), TOY.buffer, next).out) }); }
  { const next = rng(TOY.seed); rows.push({ label: 'shard order + buffer', ...mixOf(bufferShuffle(idsOf(shardOrder('shards', next)), TOY.buffer, next).out) }); }
  { const next = rng(TOY.seed); rows.push({ label: 'full shuffle', ...mixOf(shuffled(idsOf(shardOrder('seq', next)), next)) }); }
  return rows;
}
// A crash after `crashAt` examples, then a restart from the saved read position (the shard and the example in it).
export function resumeRun(b) {
  const ids = idsOf(shardOrder('seq', rng(TOY.seed)));
  const first = bufferShuffle(ids, b, rng(TOY.seed), TOY.crashAt);
  const rest = bufferShuffle(ids.slice(first.read), b, rng(TOY.seed2));
  const seen = new Set([...first.out, ...rest.out]);
  const shard = Math.floor(first.read / TOY.perShard), inShard = first.read % TOY.perShard;
  return { b, lost: nDocs() - seen.size, shard, inShard, read: first.read };
}

// ---- versioning: one hash per shard file, one id for the list ----------------------------------------------------------------
// SHA-256 in plain JavaScript (the page runs in a browser, where node:crypto does not exist); the Python cell uses hashlib.
const K = Array.from({ length: 64 }, (_, i) => { let n = 2, c = 0; for (; c <= i; n++) { let p = true; for (let d = 2; d * d <= n; d++) if (n % d === 0) { p = false; break; } if (p) { if (c === i) break; c++; } } return Math.floor((Math.cbrt(n) % 1) * 2 ** 32) >>> 0; });
function sha(str) {
  const bytes = new TextEncoder().encode(str), l = bytes.length, n = (((l + 9 + 63) >> 6) << 6), m = new Uint8Array(n);
  m.set(bytes); m[l] = 0x80; const dv = new DataView(m.buffer); dv.setUint32(n - 4, (l * 8) >>> 0); dv.setUint32(n - 8, Math.floor(l * 8 / 2 ** 32));
  const H = [2, 3, 5, 7, 11, 13, 17, 19].map((p) => Math.floor((Math.sqrt(p) % 1) * 2 ** 32) >>> 0), w = new Array(64);
  const rr = (x, k) => (x >>> k) | (x << (32 - k));
  for (let o = 0; o < n; o += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(o + i * 4);
    for (let i = 16; i < 64; i++) { const a = rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ (w[i - 15] >>> 3), b = rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ (w[i - 2] >>> 10); w[i] = (w[i - 16] + a + w[i - 7] + b) >>> 0; }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const t1 = (h + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) >>> 0, t2 = ((rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    [a, b, c, d, e, f, g, h].forEach((v, i) => { H[i] = (H[i] + v) >>> 0; });
  }
  return H.map((v) => v.toString(16).padStart(8, '0')).join('');
}
const docText = (d) => `${d}:${(d * RNG.mul) % RNG.mod}`;
const cut = (docs) => { const out = []; for (let i = 0; i < docs.length; i += TOY.perShard) out.push(docs.slice(i, i + TOY.perShard).join('\n')); return out; };
const manifest = (files) => files.map((f) => sha(f));
const versionId = (hashes) => sha(hashes.map((h, k) => `shard-${String(k).padStart(5, '0')} ${h}`).join('\n')).slice(0, 12);
export function versions() {
  const base = Array.from({ length: nDocs() }, (_, d) => docText(d));
  const h0 = manifest(cut(base)), v0 = versionId(h0), old = new Set(h0);
  const edited = base.slice(); edited[1300] = `${1300}:corrected`;
  const h1 = manifest(cut(edited));
  const front = [`${-1}:new`, ...base], h2 = manifest(cut(front));
  const tail = [...base, ...Array.from({ length: TOY.perShard }, (_, i) => docText(nDocs() + i))], h3 = manifest(cut(tail));
  const survive = (h) => h.filter((x) => old.has(x)).length;
  return {
    v0, v1: versionId(h1), changedEdit: h0.filter((x, k) => h1[k] !== x).length, survEdit: survive(h1),
    survFront: survive(h2), shardsFront: h2.length, survTail: survive(h3), shardsTail: h3.length, files: h0.length,
  };
}

// ---- arithmetic around the corpus --------------------------------------------------------------------------------------------
export function split(n, readers) { const lo = Math.floor(n / readers), extra = n % readers; return { lo, hi: extra ? lo + 1 : lo, nHi: extra }; }
let memo = null;
export function story() {
  if (memo) return memo;
  const bq = bytesPerId(CORPUS.qwenVocab), bl = bytesPerId(CORPUS.llamaVocab);
  const bytesQ = CORPUS.tokens * bq, bytesL = CORPUS.tokens * bl;
  const nBig = Math.ceil(bytesQ / (SHARD_GB.big * 1e9)), nSmall = Math.ceil(bytesQ / (SHARD_GB.small * 1e9));
  const rate = COURSE.bytes / COURSE.secs, readers = READERS.gpus * READERS.workers;
  memo = {
    bq, bl, tbQ: bytesQ / 1e12, tbL: bytesL / 1e12, vocabX: CORPUS.qwenVocab / CORPUS.twoByteIds,
    nBig, nSmall, foldersBig: Math.ceil(nBig / HUB.folder), foldersSmall: Math.ceil(nSmall / HUB.folder),
    course: { gib: COURSE.bytes / 2 ** 30, mbs: rate / 1e6, hours: bytesQ / rate / 3600, rssGib: COURSE.rssMB / 1024, perRow: COURSE.bytes / COURSE.rows },
    readers, perReader: split(nBig, readers), many: split(nBig, READERS.many), toyReaders: split(nShards(), READERS.gpus),
    docs: nDocs(), shards: nShards(), mix: shuffleRuns(), plain: resumeRun(0), buffered: resumeRun(TOY.buffer), ver: versions(),
  };
  memo.lostShare = memo.buffered.lost / nDocs();
  return memo;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const tb = (x) => `${fmtInt(Math.round(x))} TB`;
export const CMD = {
  stream: 'load_dataset(name, split="train", streaming=True)',
  shuffle: 'dataset.shuffle(seed=42, buffer_size=10_000)',
  state: 'iterable_dataset.state_dict()',
  rev: 'load_dataset(name, revision=commit_hash)',
  reshard: 'dataset.reshard()',
  toIter: 'dataset.to_iterable_dataset(num_shards=64)',
};
export const FORMULA = { bytes: 'tokens × bytes per id', shards: 'bytes ÷ shard size', split: 'shards ÷ readers' };
export const EXPR = {
  size: `${(CORPUS.tokens / 1e12)} trillion tokens × ${bytesPerId(CORPUS.qwenVocab)} bytes`,
  shards: `${tb(CORPUS.tokens * bytesPerId(CORPUS.qwenVocab) / 1e12)} ÷ ${SHARD_GB.big} GB`,
  split: `${fmtInt(Math.ceil(CORPUS.tokens * bytesPerId(CORPUS.qwenVocab) / (SHARD_GB.big * 1e9)))} ÷ ${READERS.many}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't10-datasets-at-scale/', DS = D + 'datasets-5.2.0-', HB = D + 'hub-docs-', MS = D + 'mosaic-streaming-v0.13.0-README.md', WD = D + 'webdataset-v0.2.107-README.md', CR = D + 'course-ch5-4-big-data.md';
export const Q = {
  fineweb: ['15-trillion token dataset of text sourced from 96 Common Crawl snapshots.', 't2-cleaning-web-scale/arxiv-2406.17557.txt'],
  qwenVocab: ['"vocab_size": 151936', 'Qwen_Qwen3-8B-config.json'],
  llamaVocab: ['"vocab_size": 32000', 'NousResearch_Llama-2-70b-hf-config.json'],
  pile: ["if we tried to download the Pile in its entirety, we'd need 825 GB of free disk space!", CR],
  mmapShare: ['Memory-mapped files can also be shared across multiple processes', CR],
  courseRam: ['RAM used: 5678.33 MB', CR],
  courseBytes: ['Dataset size in bytes : 20979437051', CR],
  courseSpeed: ['Iterated over 15518009 examples (about 19.5 GB) in 64.2s, i.e. 0.304 GB/s', CR],
  rssCaveat: ['This measurement also includes the memory used by the Python interpreter and the libraries we\'ve loaded', CR],
  indices: ['the speed can become 10x slower.', DS + 'mapstyle-vs-iterable.md'],
  shardsShuffle: ['shuffles the shards order and use a shuffle buffer when you start iterating', DS + 'stream.md'],
  workers: ['assigns 64 / 4 = 16 shards from the shuffled list of shards to each worker when you start iterating', DS + 'stream.md'],
  bufferDefault: ['By default, the buffer size is 1,000.', DS + 'stream.md'],
  bufferReplace: ['Selected examples in the buffer are replaced with new examples.', DS + 'stream.md'],
  fewFiles: ['If your dataset has few files, you can improve shuffling quality by calling', DS + 'mapstyle-vs-iterable.md'],
  takeSkip: ['`take` and `skip` prevent future calls to `shuffle` because they lock in the order of the shards.', DS + 'stream.md'],
  interleave: ['the interleaved dataset has 32 = min(32, 48, 128) shards', DS + 'stream.md'],
  stateKeeps: ['keeps track of the current shard being read and the example index in the current shard', DS + 'stream.md'],
  resumeSkip: ['Then it reads the shard and skips examples until it reaches the exact example from the checkpoint.', DS + 'stream.md'],
  tenShards: ['fills the buffer using up to `max_buffer_input_shards` shards at a time (default is 10), which greatly improves the quality of the shuffling.', DS + 'stream.md'],
  bufferLost: ['examples from shuffle buffers are lost when resuming and the buffers are refilled with new data.', DS + 'stream.md'],
  hubFiles: ['Files per repo | <100k | merge data into fewer files', HB + 'storage-limits.md'],
  hubFolder: ['Entries per folder | <10k | use subdirectories in repo', HB + 'storage-limits.md'],
  hubSize: ['File size | <200GB | split data into chunked files', HB + 'storage-limits.md'],
  hubTar: ['Create 1-5GB tar shards', HB + 'datasets-upload-guide-llm.md'],
  hubGit: ['which means that version control and collaboration are core elements of the Hub.', HB + 'repositories.md'],
  hubXet: ['enabling chunk-level deduplication, smaller uploads, and faster downloads.', HB + 'repositories.md'],
  hubRev: ['tag name, or branch name, or commit hash', DS + 'loading.md'],
  hubSquash: ['Be aware that this is a non-revertible operation.', HB + 'storage-limits.md'],
  hubCommits: ['the user experience on the Hub starts to degrade after a few thousand commits', HB + 'storage-limits.md'],
  wdTar: ['files that belong together and make up a training sample share the same basename', WD],
  wdSeq: ['The WebDataset representation allows writing purely sequential I/O pipelines for large-scale deep learning.', WD],
  wdRandom: ['(3x-10x for local drives compared to random access)', WD],
  wdBalance: ['achieving an exactly balanced number of training samples across many compute nodes for a fixed epoch size is tricky', WD],
  msOrder: ['samples are in the same order regardless of the number of GPUs, nodes, or CPU workers.', MS],
  msResume: ['StreamingDataset lets you resume training in seconds, not hours, in the middle of a long training run.', MS],
  msCache: ['Dynamically delete least recently used shards in order to keep disk usage under a specified limit.', MS],
};
export const say = (k) => Q[k][0];

const GD = `https://github.com/huggingface/datasets/blob/${VERSION}/docs/source/`;
const HBG = 'https://github.com/huggingface/hub-docs/blob/71e2ab8b3256c197e3237ff1dc95b596f1eafe5b/docs/hub/';
export const SOURCES = {
  stream: { label: `Hugging Face Datasets ${VERSION} docs: stream`, url: GD + 'stream.mdx' },
  mapIter: { label: `Hugging Face Datasets ${VERSION} docs: differences between Dataset and IterableDataset`, url: GD + 'about_mapstyle_vs_iterable.mdx' },
  loading: { label: `Hugging Face Datasets ${VERSION} docs: load a dataset (the revision argument)`, url: GD + 'loading.mdx' },
  course: { label: 'Hugging Face LLM course, chapter 5, section 4: Big data? Datasets to the rescue!', url: 'https://github.com/huggingface/course/blob/8b893f0ede6c781045692a7f892f25a0c92b4805/chapters/en/chapter5/4.mdx' },
  hubLimits: { label: 'Hugging Face Hub docs: storage limits and repository recommendations', url: HBG + 'storage-limits.md' },
  hubRepos: { label: 'Hugging Face Hub docs: repositories', url: HBG + 'repositories.md' },
  hubUpload: { label: 'Hugging Face Hub docs: dataset upload decision guide', url: HBG + 'datasets-upload-guide-llm.md' },
  webdataset: { label: 'WebDataset README (v0.2.107)', url: 'https://github.com/webdataset/webdataset/blob/v0.2.107/README.md' },
  mosaic: { label: 'MosaicML streaming README (v0.13.0)', url: 'https://github.com/mosaicml/streaming/blob/v0.13.0/README.md' },
  fineweb: { label: 'Penedo et al., The FineWeb Datasets (arXiv 2406.17557)', url: 'https://arxiv.org/abs/2406.17557' },
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  llama2Config: { label: 'Llama-2-70b-hf config.json (NousResearch copy)', url: 'https://huggingface.co/NousResearch/Llama-2-70b-hf/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a training or evaluation set is too big for one disk, or when several people must use exactly the same data.',
  rows: [
    { want: 'Read a corpus bigger than your disk.', do: 'Load it with `streaming=True`, or write it out as shards (Parquet or tar files) and read them in order from object storage.', check: 'Time one pass over a few shards on the real network before planning an epoch.' },
    { want: 'Mix well from sorted data.', do: 'Keep many shards, shuffle their order, and add a shuffle buffer. If a dataset has only a few files, reshard it before shuffling.', check: 'Print the source of the first thousand examples; one source dominating means the mix is too weak.' },
    { want: 'Survive a crash without repeating or skipping data.', do: 'Save the reader state (shard and example position) next to every model checkpoint, and restore both together.', check: 'Kill a small run on purpose and compare the examples seen with an uninterrupted run. A shuffle buffer loses its contents.' },
    { want: 'Say which data a model saw.', do: 'Pin the dataset by commit hash with the `revision` argument, and record that hash in the run record.', check: 'Reload by the recorded hash on another machine and compare the shard checksums.' },
    { want: 'Stay inside the Hub repository limits.', do: 'Keep files per repo and entries per folder under the recommended counts by choosing a larger shard size or subfolders.', check: 'Count files and folder entries before the first upload, not after the push fails.' },
  ],
};

export const DEEPER = [
  { title: 'Datasets docs: stream', url: SOURCES.stream.url, why: 'Every call used here: shuffle buffer, shards, take and skip, state_dict, resharding, and how interleaving sets the shard count.' },
  { title: 'Hub storage limits', url: SOURCES.hubLimits.url, why: 'The recommended counts and sizes for files, folders and commits, and what squashing history does.' },
  { title: 'WebDataset README', url: SOURCES.webdataset.url, why: 'The tar-shard format, why sequential reads matter, and the limits the authors name.' },
  { title: 'MosaicML streaming README', url: SOURCES.mosaic.url, why: 'A different design that keeps the sample order the same on any number of GPUs, with the authors\' claims.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why does a Qwen3-8B token cost four bytes in a stored corpus, when a Llama-2 token costs two?',
      a: `An id must fit in the stored width. Qwen3-8B's vocabulary has ${fmtInt(CORPUS.qwenVocab)} ids, more than the ${fmtInt(CORPUS.twoByteIds)} that two bytes hold, so ${s.bq} bytes; Llama-2's ${fmtInt(CORPUS.llamaVocab)} fit in ${s.bl}. Our arithmetic: ${EXPR.size} = ${tb(s.tbQ)}.` },
    { q: 'A sorted corpus is read with only a shuffle buffer. What goes wrong, and what two things fix it?',
      a: `The buffer can only mix what it holds, so early output comes from the first source or two: in our toy, ${s.mix[1].distinct} of ${TOY.sources} sources in the first ${fmtInt(TOY.window)} examples with a buffer of ${fmtInt(TOY.buffer)}. Shuffling the shard order first and keeping many shards fixes it: ${s.mix[2].distinct} of ${TOY.sources}.` },
    { q: 'What does a data loader need to save so a run can resume, and what is still lost?',
      a: `The shard being read and the position in it. With a shuffle buffer the examples held in memory at the crash are lost: ${fmtInt(s.buffered.lost)} of ${fmtInt(s.docs)} in our toy. With no buffer, ${fmtInt(s.plain.lost)} are lost.` },
    { q: `Why does ${fmtInt(s.nBig)} shards over ${READERS.many} readers matter?`,
      a: `${EXPR.split} does not divide evenly: ${s.many.nHi} readers get ${s.many.hi} shards and the rest get ${s.many.lo}. The extra shard is small, but readers that stop at different times make the others wait in synchronous training (our reading).` },
    { q: 'You re-cut a dataset into shards after adding one example at the front. What happens to the shard hashes, and what would have been better?',
      a: `In our toy, none of the ${s.ver.files} old hashes survive, because every cut point moves. Appending new shards instead kept ${s.ver.survTail} of ${s.ver.files}. A new commit id per change, recorded in the run, is what lets you say which data a model saw.` },
  ];
}
