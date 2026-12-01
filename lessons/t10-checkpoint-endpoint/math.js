// Lesson 10.5, "From checkpoint to endpoint": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-checkpoint-endpoint/ (its README.txt says how each was made).
// tests/check-t10-checkpoint-endpoint.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const U64 = 8;                                     // bytes of the size field that opens a safetensors file
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the running example for Track 10: the public repo Qwen/Qwen3-8B, pinned at one commit --------------------------------------
export const REPO = { id: 'Qwen/Qwen3-8B', commit: 'b968826d9c46dd6066d109eabc6255188de91218' };
export const QW = { hidden: 4096, layers: 36, inter: 12288, vocab: 151936, heads: 32, kv: 8, head: 128, maxPos: 40960, dtypeBytes: 2 };   // config.json; BF16 = 2 bytes
// files of that commit: name, bytes, kind (the Hub's file listing with sizes, saved in hf/model-Qwen_Qwen3-8B.json)
export const FILES = [
  ['.gitattributes', 1570, 'other'], ['LICENSE', 11343, 'docs'], ['README.md', 16660, 'docs'], ['config.json', 728, 'config'],
  ['generation_config.json', 239, 'config'], ['merges.txt', 1671853, 'tokenizer'],
  ['model-00001-of-00005.safetensors', 3996250744, 'weights'], ['model-00002-of-00005.safetensors', 3993160032, 'weights'],
  ['model-00003-of-00005.safetensors', 3959604768, 'weights'], ['model-00004-of-00005.safetensors', 3187841392, 'weights'],
  ['model-00005-of-00005.safetensors', 1244659840, 'weights'], ['model.safetensors.index.json', 32878, 'index'],
  ['tokenizer.json', 11422654, 'tokenizer'], ['tokenizer_config.json', 9732, 'tokenizer'], ['vocab.json', 2776833, 'tokenizer'],
];
export const INDEX_TOTAL = 16381470720;                    // model.safetensors.index.json, metadata.total_size
export const WEIGHT_NAMES = 399;                           // entries in its weight_map
// the first 128 bytes of the last shard (fetched with an HTTP range request; no weights): 8 bytes N, then N bytes of header
export const HEADER5 = { n: 120, text: '{"__metadata__":{"format":"pt"},"lm_head.weight":{"dtype":"BF16","shape":[151936,4096],"data_offsets":[0,1244659712]}}  ' };
export const SHARD_CAP = 4000000000;                       // our reading: the cap that reproduces Qwen's shards (checked against the real index)
export const SAVE_DEFAULT_GB = 50;                         // transformers v5.24.1 docs: shards checkpoints larger than this
export const LINK_GBIT = 1;                                // our assumption: a 1 gigabit per second link, to size a download
export const GEN = { text: '{\n    "bos_token_id": 151643,\n    "do_sample": true,\n    "eos_token_id": [\n        151645,\n        151643\n    ],\n    "pad_token_id": 151643,\n    "temperature": 0.6,\n    "top_k": 20,\n    "top_p": 0.95,\n    "transformers_version": "4.51.0"\n}', blob: '20a8a9156fc8c3f25295ca067f61fdf120d517c5' };
export const SAMPLING = { think: { temperature: 0.6, topP: 0.95, topK: 20 }, plain: { temperature: 0.7, topP: 0.8, topK: 20 } };   // model card
export const CARD = { params: '8.2B', native: '32,768', prompt: '8,192' };  // model card text

// ---- Qwen3-8B's tensors, in module order, from config.json -----------------------------------------------------------------------
export function qwenTensors() {
  const { hidden: h, layers: L, inter: I, vocab: V, heads, kv, head: d } = QW, q = heads * d, k = kv * d, out = [];
  out.push({ name: 'model.embed_tokens.weight', params: V * h });
  for (let l = 0; l < L; l++) {
    const p = `model.layers.${l}.`;
    [['self_attn.q_proj.weight', h * q], ['self_attn.k_proj.weight', h * k], ['self_attn.v_proj.weight', h * k], ['self_attn.o_proj.weight', q * h],
      ['self_attn.q_norm.weight', d], ['self_attn.k_norm.weight', d], ['mlp.gate_proj.weight', h * I], ['mlp.up_proj.weight', h * I],
      ['mlp.down_proj.weight', h * I], ['input_layernorm.weight', h], ['post_attention_layernorm.weight', h]].forEach(([n, s]) => out.push({ name: p + n, params: s }));
  }
  out.push({ name: 'model.norm.weight', params: h }, { name: 'lm_head.weight', params: V * h });
  return out;
}
// Greedy packing: add tensors in order; start a new shard when the next one would not fit under the cap.
export function pack(sizes, cap) {
  const shards = [];
  let cur = null;
  sizes.forEach((b, i) => {
    if (!cur || cur.data + b > cap) { cur = { data: 0, from: i, count: 0 }; shards.push(cur); }
    cur.data += b; cur.count++;
  });
  return shards;
}

// ---- the toy: our own small "fine-tune", written as safetensors bytes, then checked --------------------------------------------
export const TOY = { seed: 5, cap: 700, dtype: 'F32', bytes: 4,
  tensors: [['embed.weight', [16, 8]], ['layers.0.w', [8, 8]], ['layers.0.b', [8]], ['layers.1.w', [8, 8]], ['layers.1.b', [8]], ['head.weight', [16, 8]]] };
const prod = (a) => a.reduce((x, y) => x * y, 1);
function toyValues() {
  let x = TOY.seed;
  return TOY.tensors.map(([name, shape]) => ({ name, shape, vals: Array.from({ length: prod(shape) }, () => { x = (x * RNG.mul) % RNG.mod; return Math.fround(x / RNG.mod - 0.5); }) }));
}
const enc = (t) => new TextEncoder().encode(t);
// safetensors layout (sources: the format section of its README): 8 bytes N (little-endian), N bytes of JSON header, then the data
export function writeShard(list, tail = 0) {
  const hdr = { __metadata__: { format: 'pt' } };
  let off = 0;
  list.forEach((t) => { const b = t.vals.length * TOY.bytes; hdr[t.name] = { dtype: TOY.dtype, shape: t.shape, data_offsets: [off, off + b] }; off += b; });
  let text = JSON.stringify(hdr);
  while (text.length % 8) text += ' ';
  const n = text.length, bytes = new Uint8Array(8 + n + off + tail), dv = new DataView(bytes.buffer);
  dv.setUint32(0, n, true); bytes.set(enc(text), 8);
  let pos = 8 + n;
  list.forEach((t) => t.vals.forEach((v) => { dv.setFloat32(pos, v, true); pos += TOY.bytes; }));
  return bytes;
}
export function readHeader(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset), n = dv.getUint32(0, true);
  return { n, hdr: JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))) };
}
export function checkShard(file, bytes) {
  const { n, hdr } = readHeader(bytes), dv = new DataView(bytes.buffer, bytes.byteOffset), buf = bytes.length - 8 - n, bad = [];
  const ents = Object.entries(hdr).filter(([k]) => k !== '__metadata__').sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0]);
  let pos = 0;
  for (const [name, e] of ents) {
    const [a, b] = e.data_offsets;
    if (b - a !== prod(e.shape) * TOY.bytes) bad.push(`${name}: bytes do not match the shape`);
    if (a !== pos) bad.push(`${name}: a hole before it`);
    pos = b;
    let nonFinite = 0;
    for (let o = a; o + TOY.bytes <= b; o += TOY.bytes) if (!Number.isFinite(dv.getFloat32(8 + n + o, true))) nonFinite++;
    if (nonFinite) bad.push(`${name}: ${nonFinite} non-finite value(s)`);
  }
  if (pos !== buf) bad.push(`${file}: ${buf - pos} bytes at the end that the header does not index`);
  return bad;
}
export function buildToyRepo(fault) {
  const list = toyValues();
  if (fault === 'nan') list[3].vals[3] = NaN;
  const shards = pack(list.map((t) => t.vals.length * TOY.bytes), TOY.cap), weightMap = {}, files = [];
  shards.forEach((sh, i) => {
    const name = `toy-0000${i + 1}-of-0000${shards.length}.safetensors`, part = list.slice(sh.from, sh.from + sh.count);
    part.forEach((t) => { weightMap[t.name] = name; });
    files.push({ name, bytes: writeShard(part, fault === 'tail' && i === 1 ? TOY.bytes : 0) });
  });
  const total = list.reduce((s, t) => s + t.vals.length * TOY.bytes, 0);
  if (fault === 'drop') delete weightMap['head.weight'];
  return { files, index: { metadata: { total_size: fault === 'total' ? Math.floor(total / 2) : total }, weight_map: weightMap } };
}
export function checkRepo(repo) {
  const bad = [], held = new Set();
  let sum = 0;
  for (const f of repo.files) {
    bad.push(...checkShard(f.name, f.bytes));
    const { hdr } = readHeader(f.bytes);
    for (const [k, e] of Object.entries(hdr)) {
      if (k === '__metadata__') continue;
      held.add(k); sum += e.data_offsets[1] - e.data_offsets[0];
      if (!(k in repo.index.weight_map)) bad.push(`index lacks ${k}`);
      else if (repo.index.weight_map[k] !== f.name) bad.push(`index puts ${k} in the wrong file`);
    }
  }
  for (const k of Object.keys(repo.index.weight_map)) if (!held.has(k)) bad.push(`index names ${k} but no file holds it`);
  if (repo.index.metadata.total_size !== sum) bad.push(`index total_size ${repo.index.metadata.total_size} but tensors hold ${sum}`);
  return bad;
}
export const FAULTS = [['clean repo', null], ['one weight value broken', 'nan'], ['stray bytes at a shard end', 'tail'], ['one name dropped from the index', 'drop'], ['total_size from a half-size guess', 'total']];
export function toy() {
  const repo = buildToyRepo(null);
  return {
    files: repo.files.map((f) => ({ name: f.name, bytes: f.bytes.length })), total: repo.index.metadata.total_size, shards: repo.files.length,
    header: repo.files.map((f) => readHeader(f.bytes).n),
    runs: FAULTS.map(([label, f]) => ({ label, found: checkRepo(buildToyRepo(f)) })),
  };
}

// ---- the story: every derived number --------------------------------------------------------------------------------------------
export function story() {
  const T = qwenTensors(), params = T.reduce((s, t) => s + t.params, 0), bytes = params * QW.dtypeBytes;
  const sizes = T.map((t) => t.params * QW.dtypeBytes), plan = pack(sizes, SHARD_CAP);
  const shardFiles = FILES.filter((f) => f[2] === 'weights').map((f) => f[1]);
  const repo = FILES.reduce((s, f) => s + f[1], 0), weights = shardFiles.reduce((s, b) => s + b, 0);
  const tok = FILES.filter((f) => f[2] === 'tokenizer').reduce((s, f) => s + f[1], 0);
  const headers = shardFiles.map((fb, i) => fb - plan[i].data - U64);
  const head = { n: HEADER5.n, data: shardFiles[4] - U64 - HEADER5.n };
  const lm = QW.vocab * QW.hidden * QW.dtypeBytes;
  const t = toy();
  return {
    files: FILES.length, repo, weights, tok, rest: repo - weights - tok, weightShare: weights / repo, restShare: (repo - weights - tok) / repo,
    params, bytes, fp32: params * 4, tensors: T.length, plan, shardFiles, headers, headerTotal: headers.reduce((s, x) => s + x, 0),
    head, lm, lmShare: lm / bytes, embedParams: QW.vocab * QW.hidden,
    dlS: (repo * 8) / (LINK_GBIT * 1e9), weightsGB: weights / 1e9, repoGB: repo / 1e9,
    shortHash: REPO.commit.slice(0, 7), hashLen: REPO.commit.length,
    kinds: Object.fromEntries(['config', 'index', 'docs', 'other', 'tokenizer', 'weights'].map((k) => [k, FILES.filter((f) => f[2] === k).reduce((s, f) => s + f[1], 0)])),
    cfgIdx: FILES.filter((f) => f[2] === 'config' || f[2] === 'index').reduce((a, f) => a + f[1], 0),
    headerMin: Math.min(...headers), headerMax: Math.max(...headers),
    toy: t, faults: t.runs.slice(1).filter((r) => r.found.length === 1).length,
    ctxGap: QW.maxPos - 32768,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const fmtKB = (b) => `${(b / 1e3).toFixed(1)} KB`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const CMD = {
  load: `AutoModelForCausalLM.from_pretrained("${REPO.id}", revision="<commit>")`,
  serve: `vllm serve ${REPO.id} --revision <commit> --served-model-name <name>`,
  revision: '--revision',
  served: '--served-model-name',
  genCfg: '--generation-config vllm',
  gitBlob: 'sha1("blob " + size + NUL + file bytes)',
};
export const FORMULA = { size: 'parameters × bytes per value = file bytes', header: '8 bytes (N) + N bytes of JSON + the data' };
export const EXPR = {
  size: `${fmtInt(story().params)} × ${QW.dtypeBytes} = ${fmtInt(story().bytes)} bytes`,
  shard: `cap ${fmtInt(SHARD_CAP)} bytes`,
  head: `${U64} + ${HEADER5.n} + ${fmtInt(story().head.data)} = ${fmtInt(U64 + HEADER5.n + story().head.data)}`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't10-checkpoint-endpoint/';
const ST = T + 'safetensors-v0.8.0-README.md', MC = T + 'hubdocs-model-cards.md', TR = T + 'transformers-v5.24.1-models.md', PK = T + 'hubdocs-security-pickle.md';
const DL = T + 'hfhub-v2.5.0-download.md', CA = T + 'hfhub-v2.5.0-manage-cache.md', VM = T + 'vllm/vllm-v0.34.0-vllm-config-model.py', QR = T + 'hf/Qwen3-8B-README.md', OS = T + 'osi-open-source-ai-definition.txt';
export const Q = {
  fmtN: ['8 bytes: `N`, an unsigned little-endian 64-bit integer, containing the size of the header', ST],
  fmtJson: ['N bytes: a JSON UTF-8 string representing the header.', ST],
  fmtOffsets: ['with `BEGIN` as the starting offset and `END` as the one-past offset (so total tensor byte size = `END - BEGIN`)', ST],
  fmtHoles: ['The byte buffer needs to be entirely indexed, and cannot contain holes.', ST],
  fmtNan: ['Tensor values are not checked against, in particular NaN and +/-Inf could be in the file', ST],
  pickleUnsafe: ['Pickle: Unsafe, runs arbitrary code', ST],
  pickleHub: ['it allows more flexibility by giving the ability to users to run python code at de-serialization time', PK],
  shardIndex: ['also creates an index file mapping parameter names to their shard files. The index contains two keys, `metadata` and `weight_map`.', TR],
  shardTotal: ['`metadata` stores the total model size.', TR],
  shardLoad: ['Parameters load in parallel and peak memory only depends on model size.', TR],
  shardDefault: ['automatically shards checkpoints larger than 50GB.', TR],
  hubGit: ['which means that version control and collaboration are core elements of the Hub.', T + 'hubdocs-repositories.md'],
  revParam: ['at a particular version (e.g. from a specific branch, a PR, a tag or a commit hash).', DL],
  fullHash: ['When using the commit hash, it must be the full-length hash instead of a 7-character commit hash.', DL],
  cacheResolve: ['the one needed to resolve the branch or tag name into a commit hash.', CA],
  vllmRevision: ['The specific model version to use. It can be a branch name, a tag name, or a commit id.', VM],
  vllmServed: ['If not specified, the model name will be the same as the `--model` argument.', VM],
  vllmTrustOff: ['trust_remote_code: bool = False', VM],
  vllmTrust: ['Trust remote code (e.g., from HuggingFace) when downloading the model and tokenizer.', VM],
  vllmGenAuto: ['the model\'s defaults if `self.generation_config="auto"`', VM],
  vllmGenPath: ['generation config will be loaded from model path', VM],
  vllmGenVllm: ['If set to `"vllm"`, no generation config is loaded, vLLM defaults will be used.', VM],
  cardWhy: ['Model cards are essential for discoverability, reproducibility, and sharing!', MC],
  cardIs: ['You can find a model card as the `README.md` file in any model repo.', MC],
  cardShould: ['its intended uses & potential limitations, including biases and ethical considerations', MC],
  cardYaml: ['section at the top that contains metadata about the model.', MC],
  cardLicense: ['license: apache-2.0', QR],
  cardParams: ['Number of Parameters: 8.2B', QR],
  cardNative: ['Context Length: 32,768 natively', QR],
  cardThink: ['For thinking mode (`enable_thinking=True`), use `Temperature=0.6`, `TopP=0.95`, `TopK=20`, and `MinP=0`.', QR],
  cardPlain: ['For non-thinking mode (`enable_thinking=False`), we suggest using `Temperature=0.7`, `TopP=0.8`, `TopK=20`, and `MinP=0`.', QR],
  cardCtx: ['This allocation includes reserving 32,768 tokens for outputs and 8,192 tokens for typical prompts', QR],
  osiFreedoms: ['An Open Source AI is an AI system made available under terms and in a way that grant the freedoms', OS],
  osiPrecondition: ['A precondition to exercising these freedoms is to have access to the preferred form to make modifications to the system.', OS],
  osiElements: ['The preferred form of making modifications to a machine-learning system must include all the elements below:', OS],
  osiWeights: ['must include the data information and code used to derive those parameters.', OS],
  osiMechanism: ['does not require a specific legal mechanism for assuring that the model parameters are freely available to all.', OS],
  cardOld: ['With `transformers<4.51.0`, you will encounter the following error:', QR],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/', HD = 'https://github.com/huggingface/hub-docs/blob/71e2ab8b3256c197e3237ff1dc95b596f1eafe5b/docs/hub/';
export const SOURCES = {
  safetensors: { label: 'safetensors v0.8.0 README: the file format, and why not pickle', url: GH + 'huggingface/safetensors/blob/v0.8.0/README.md' },
  transformers: { label: 'Transformers v5.24.1 docs: models, sharded checkpoints and the index file', url: GH + 'huggingface/transformers/blob/v5.24.1/docs/source/en/models.md' },
  modelCards: { label: 'Hugging Face Hub docs: model cards (commit 71e2ab8b)', url: HD + 'model-cards.md' },
  pickle: { label: 'Hugging Face Hub docs: pickle scanning (commit 71e2ab8b)', url: HD + 'security-pickle.md' },
  repos: { label: 'Hugging Face Hub docs: repositories (commit 71e2ab8b)', url: HD + 'repositories.md' },
  download: { label: 'huggingface_hub v2.5.0 docs: download files, the revision parameter', url: GH + 'huggingface/huggingface_hub/blob/v2.5.0/docs/source/en/guides/download.md' },
  cache: { label: 'huggingface_hub v2.5.0 docs: manage the cache', url: GH + 'huggingface/huggingface_hub/blob/v2.5.0/docs/source/en/guides/manage-cache.md' },
  vllmModel: { label: 'vLLM v0.34.0: model config (revision, served model name, generation config, remote code)', url: GH + 'vllm-project/vllm/blob/v0.34.0/vllm/config/model.py' },
  qwenRepo: { label: `Hugging Face: ${REPO.id} at commit ${REPO.commit.slice(0, 8)} (file list, model card, configs, index, one shard header)`, url: `https://huggingface.co/${REPO.id}/tree/${REPO.commit}` },
  osi: { label: 'Open Source Initiative: The Open Source AI Definition (page fetched 1 Dec 2026)', url: 'https://opensource.org/ai/open-source-ai-definition' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you hand a trained model to another person, team or server.',
  rows: [
    { want: 'Save weights others can load safely.', do: 'Write safetensors files, not pickle files, and keep the index file with the shards.', check: 'Parameters times bytes per value equals the index total; the checker from this lesson reports no problem.' },
    { want: 'Make every download the same model.', do: 'Tag a release, and give servers and jobs the full commit hash as the revision, never a branch name.', check: 'Look at the revision folder name in the download cache (one folder per commit) and compare it with the hash you released.' },
    { want: 'Say what the model is and is not.', do: 'Fill the model card: licences (model, code, data; open weights is not open source), base model, intended use, limits, training data and the sampling settings you tested.', check: 'Every number in the card matches config.json and generation_config.json, or the card says why it differs.' },
    { want: 'Ship the defaults you mean.', do: 'Put the sampling settings you tested in generation_config.json, and name the server settings in the card.', check: 'Send a request with no sampling fields and compare the answer with one that sets them.' },
    { want: 'Serve it by a name that does not change.', do: 'Start the server with the pinned revision and a fixed served model name; keep remote code off unless you have read it.', check: 'Ask the server for its model list and confirm the name your clients use.' },
  ],
};

export const DEEPER = [
  { title: 'safetensors README', url: SOURCES.safetensors.url, why: 'The exact byte layout, the rules for the header, and the comparison with pickle and other formats.' },
  { title: 'Hub docs: model cards', url: SOURCES.modelCards.url, why: 'What a card should say, how its metadata header works, and the template to start from.' },
  { title: 'huggingface_hub: download and the cache', url: SOURCES.download.url, why: 'How a revision (branch, tag or commit) becomes files on disk, and how the cache keeps one folder per commit.' },
  { title: 'vLLM model config', url: SOURCES.vllmModel.url, why: 'Every setting a server reads from a model repo: revision, name, generation defaults and remote code.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'A checkpoint has some number of parameters stored in BF16. How can you tell its size before you download it?',
      a: `${FORMULA.size}. For Qwen3-8B: ${EXPR.size}, and the index file's total_size is ${fmtInt(INDEX_TOTAL)}. If the stored bytes were double that, the values would be FP32, not BF16.` },
    { q: 'Why does a safetensors file start with the size of its header?',
      a: `The reader takes the first ${U64} bytes as N, reads N bytes of JSON, and then knows every tensor's name, type, shape and byte range without loading the data. Our check on a real header: ${EXPR.head} bytes, the size the Hub lists for that file.` },
    { q: `Two servers start from "${REPO.id}" a week apart. Why might they serve different weights, and what prevents it?`,
      a: `A branch name moves when someone commits to it. A full commit hash (${s.hashLen} characters; the docs say a ${s.shortHash.length}-character short hash is not accepted) names one state of every file. Give the server the hash as ${CMD.revision}.` },
    { q: 'The format does not check the values. What did our toy checker add?',
      a: `It scans for NaN and infinity, checks that offsets leave no hole, and checks the index against the files. Of the ${fmtInt(t.runs.length - 1)} damaged toy repos, it reported exactly one problem in each of ${fmtInt(s.faults)}.` },
    { q: 'Qwen3-8B ships generation_config.json with temperature, top-p and top-k. What does a vLLM server do with it, and what should you check?',
      a: `By default it loads that file and uses it as the default sampling settings (our reading of the setting's text). The card also suggests different settings for non-thinking mode (temperature ${SAMPLING.plain.temperature}, top-p ${SAMPLING.plain.topP}), so a service that turns thinking off should send its own values.` },
  ];
}
