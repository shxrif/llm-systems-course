// Lesson 2.18, "Cleaning web-scale data": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-cleaning-web-scale/ (README.txt there says how each was saved).
// tests/check-t2-cleaning-web-scale.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- the recipe the FineWeb paper used (and the RefinedWeb paper before it) -------------------------------------------------
export const FW = { ngram: 5, hashes: 112, bands: 14, rows: 8, target: 0.75, snapshots: 96, tokensT: 15, indivT: 20 };
export const RW = { hashes: 9000, bands: 450, rows: 20, p75: 0.76, p80: 0.994 };            // RefinedWeb: 450 buckets of 20 hashes
export const LEE = { k: 50, sigHashes: 9000, c4Pct: 3.04, c4Clusters: 280, c4Big: 5000, c4Max: 250933, bytesPerToken: 8 };
export const GLOBAL = { keptB: 31, removedB: 460, indivB: 171, keptPct: 10, removedPct: 90 };   // FineWeb, 2013-48 snapshot, billions of tokens
export const TERM_PCT = 30;                                                                   // FineWeb: terminal-punctuation filter removes around 30% of tokens

// ---- our toy corpus: seeded, made-up "documents" of word ids ----------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const P = 2147483647;                               // the prime for the hash functions
export const TOY = { seed: 7, hashSeed: 11, base: 300, copies: 60, vocab: 2000, minLen: 60, maxLen: 120, edits: [0, 20, 50, 100, 150, 250], probe: 20 };   // edits: changes per 1000 words
export const SCALE = { docs: 1e9, pairUs: 1 };             // our assumption: a billion documents, one microsecond per comparison

export const rng = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };
const mulmod = (a, x) => (((a * (x >>> 16)) % P) * 65536 + a * (x & 65535)) % P;

export function corpus() {
  const next = rng(TOY.seed), docs = [];
  for (let i = 0; i < TOY.base; i++) {
    const len = TOY.minLen + (next() % (TOY.maxLen - TOY.minLen + 1)), w = [];
    for (let k = 0; k < len; k++) w.push(next() % TOY.vocab);
    docs.push({ w, src: -1, pm: -1 });
  }
  for (let i = 0; i < TOY.copies; i++) {
    const src = (i * 5) % TOY.base, pm = TOY.edits[i % TOY.edits.length];
    const w = docs[src].w.map((x) => { const r = next(); return r % 1000 < pm ? next() % TOY.vocab : x; });
    docs.push({ w, src, pm });
  }
  return docs;
}
export function shingles(w, n = FW.ngram) {                 // the set of hashed word 5-grams
  const out = new Set();
  for (let i = 0; i + n <= w.length; i++) {
    const s = w.slice(i, i + n).map((x) => 'w' + x).join(' ');
    let h = 0; for (let c = 0; c < s.length; c++) h = (h * 131 + s.charCodeAt(c)) % P;
    out.add(h);
  }
  return out;
}
export function hashFns(n = FW.hashes) {
  const next = rng(TOY.hashSeed), A = [], B = [];
  for (let i = 0; i < n; i++) { A.push(1 + (next() % (P - 1))); B.push(next() % P); }
  return { A, B };
}
export function signature(set, H) {
  const sig = H.A.map(() => Infinity);
  for (const x of set) for (let i = 0; i < sig.length; i++) { const v = (mulmod(H.A[i], x) + H.B[i]) % P; if (v < sig[i]) sig[i] = v; }
  return sig;
}
export function jaccard(a, b) {
  let inter = 0; for (const x of a) if (b.has(x)) inter++;
  return inter / (a.size + b.size - inter);
}
export const pMatch = (s, b = FW.bands, r = FW.rows) => 1 - Math.pow(1 - Math.pow(s, r), b);   // chance a pair shares at least one bucket
export const pairsOf = (n) => (n * (n - 1)) / 2;

let memo = null;
export function story() {
  if (memo) return memo;
  const docs = corpus(), n = docs.length, sets = docs.map((d) => shingles(d.w)), H = hashFns(), sigs = sets.map((s) => signature(s, H));
  // exact copies: the whole text equal to an earlier document
  const seen = new Set(); let exact = 0;
  docs.forEach((d) => { const k = d.w.join(','); if (seen.has(k)) exact++; else seen.add(k); });
  // every pair's real similarity (what brute force would compute)
  const jac = new Map(); let truth = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const v = jaccard(sets[i], sets[j]); if (v >= FW.target) { jac.set(i * n + j, v); truth++; } }
  // buckets: documents sharing all rows hashes of one band become candidate pairs
  const cand = new Set();
  for (let b = 0; b < FW.bands; b++) {
    const by = new Map();
    sigs.forEach((sg, i) => { const k = sg.slice(b * FW.rows, (b + 1) * FW.rows).join(','); if (!by.has(k)) by.set(k, []); by.get(k).push(i); });
    for (const g of by.values()) for (let x = 0; x < g.length; x++) for (let y = x + 1; y < g.length; y++) cand.add(g[x] * n + g[y]);
  }
  let found = 0, extra = 0; for (const c of cand) { if (jac.has(c)) found++; else extra++; }
  // clusters: transitive, keep the lowest-numbered document of each
  const root = docs.map((_, i) => i), find = (x) => { while (root[x] !== x) x = root[x] = root[root[x]]; return x; };
  [...cand].sort((a, b) => a - b).forEach((c) => { const a = find(Math.floor(c / n)), b = find(c % n); if (a !== b) root[Math.max(a, b)] = Math.min(a, b); });
  const kept = docs.filter((_, i) => find(i) === i).length;
  // by edit rate: the copy pair's real similarity, whether LSH found it, and what the curve predicts
  const byRate = TOY.edits.map((pm) => {
    const idx = docs.map((d, i) => [d, i]).filter(([d]) => d.pm === pm);
    let sum = 0, f = 0, pred = 0;
    idx.forEach(([d, i]) => { const a = Math.min(d.src, i), b = Math.max(d.src, i), jv = jaccard(sets[a], sets[b]); sum += jv; pred += pMatch(jv); if (cand.has(a * n + b)) f++; });
    return { pm, n: idx.length, mean: sum / idx.length, found: f, pred };
  });
  // one probe pair: how closely do signatures agree with the real Jaccard?
  const pi = docs.findIndex((d) => d.pm === TOY.probe), ps = docs[pi].src;
  const probeJ = jaccard(sets[ps], sets[pi]);
  const agree = sigs[ps].filter((v, k) => v === sigs[pi][k]).length;
  let gap = 0; docs.forEach((d, i) => { if (d.src < 0) return; const a = sigs[d.src].filter((v, k) => v === sigs[i][k]).length / FW.hashes; gap += Math.abs(a - jaccard(sets[d.src], sets[i])); });
  gap /= TOY.copies;
  // the curves
  const grid = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9];
  const curve = grid.map((sv) => ({ s: sv, one: Math.pow(sv, FW.rows), fw: pMatch(sv), rw: pMatch(sv, RW.bands, RW.rows), wrongRw: pMatch(sv, RW.rows, RW.bands) }));
  const at = (sv) => curve.find((c) => c.s === sv);
  const pairs = pairsOf(n), bigPairs = pairsOf(SCALE.docs), years = (bigPairs * SCALE.pairUs * 1e-6) / (365.25 * 86400);
  return (memo = {
    n, pairs, exact, truth, nearOnly: truth - exact, cand: cand.size, found, extra, kept, removed: n - kept, byRate, probeJ, agree, agreeFrac: agree / FW.hashes, gap,
    avgLen: docs.reduce((a, d) => a + d.w.length, 0) / n, curve, at, bigPairs, years, keys: SCALE.docs * FW.bands, pairsPerCand: pairs / cand.size,
    hashRatio: RW.hashes / FW.hashes, p75fw: at(0.75).fw, p75rw: at(0.75).rw, p80rw: at(0.8).rw,
  });
}

// ---- formatting -------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const sci = (x) => x.toExponential(2);
export const FORMULA = {
  pairs: 'n × (n − 1) ÷ 2',
  jaccard: 'shared 5-grams ÷ all different 5-grams of the two',
  one: `s^${FW.rows}`,
  band: `1 − (1 − s^${FW.rows})^${FW.bands}`,
  rw: `1 − (1 − s^${RW.rows})^${RW.bands}`,
  minhash: 'chance two documents share the same minimum = Jaccard',
};
export const EXPR = {
  fw: `${FW.bands} × ${FW.rows} = ${FW.hashes}`,
  rw: `${RW.bands} × ${RW.rows} = ${fmtInt(RW.hashes)}`,
  scale: `${fmtInt(SCALE.docs)} documents`,
};
export const CMD = { sizes: `${FW.ngram}-grams of words` };

// ---- quotes: [text, file under sources/] ----------------------------------------------------------------------------------
const D = 't2-cleaning-web-scale/';
const FWP = D + 'arxiv-2406.17557.txt', LEEP = D + 'arxiv-2107.06499.txt', RWP = D + 'arxiv-2306.01116.txt';
export const Q = {
  fwSize: ['FineWeb, a 15-trillion token dataset derived from 96 Common Crawl snapshots', FWP],
  fwTraf: ['extracting the text content from the WARC files using the open source trafilatura library', FWP],
  fwTerm: ['the Terminal punctuation filter , by itself, gives the biggest individual boost, but removes around 30% of all tokens', FWP],
  fwEmp: ['Our design of FineWeb is primarily empirical', FWP],
  fwWord: ['obtained using an English word tokenizer', FWP],
  fwOscar: ['performs deduplication at the line level using a non-cryptographic hash algorithm', FWP],
  fwC4: ['finally deduplicates over three-line windows', FWP],
  fwMinhash: ['computed MinHashes using 112 hash functions in total, split into 14 buckets of 8 hashes each', FWP],
  fwTarget: ['targeting documents that are at least 75% similar', FWP],
  fwSame: ['Documents with the same 8 MinHashes in any bucket are considered duplicates of each other.', FWP],
  fwSig: ['a document signature is obtained by taking the minimum hash value (minhash) across all 5-grams for each hash function', FWP],
  fwTrans: ['documents A, B and C will be in the same duplicate cluster if A and C are duplicates and B and C are duplicates', FWP],
  fwKeep: ['One (randomly chosen) document is kept per duplicate', FWP],
  fwRef: ['the one from RefinedWeb, with 9000 hashes, divided into 450 buckets of 20 hashes', FWP],
  fwCost: ['this larger number of hash functions also requires a substantially larger amount of compute resources', FWP],
  fwGlobal: ['Our first approach was to apply MinHash deduplication globally to the entire dataset (all 96 snapshots).', FWP],
  fwOlder: ['the data from it that was kept (10% of the original data) was actually of worse quality than the 90% of data that was removed', FWP],
  fwKept31: ['the fully deduplicated remaining ~31 billion tokens', FWP],
  fwIndiv: ['individually deduplicating each snapshot (independently from the others), using the same parameters as before. This resulted in 20 trillion tokens of data.', FWP],
  rwTotal: ['we compute a total of 9000 minhashes', RWP],
  rwProb: ['will be marked as duplicates will be 76\\% and 99.4\\% (respectively)', RWP],
  rwLess: ['We found that using less aggressive settings, such as the 10 hashes of The Pile', RWP],
  rwSlip: ['divided into 20 buckets of 450 hashes', RWP],
  leeNear: ['small interspersed differences that make exact duplicate matching less effective', LEEP],
  leeQuad: ['computationally prohibitive with naive (quadratic) all-pair matching', LEEP],
  leeSub: ['we remove duplicate substrings from the dataset if they occur verbatim in more than one example', LEEP],
  leeK: ['we select k=50 tokens as the minimum matching substring length', LEEP],
  leeSA: ['requiring just 8 bytes per input token', LEEP],
  leeC4: ['there were 280 clusters with over 5,000 examples in them', LEEP],
  leeMax: ['including one cluster of size 250,933', LEEP],
  leeTable: ['C4 3.04% 1.59% 4.60% RealNews 13.63% 1.25% 14.35%', LEEP],
  leeSig: ['we use 5-grams and a signature of size 9,000', LEEP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  fineweb: { label: 'Penedo et al., The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale (arXiv 2406.17557)', url: 'https://arxiv.org/abs/2406.17557' },
  lee: { label: 'Lee et al., Deduplicating Training Data Makes Language Models Better (arXiv 2107.06499)', url: 'https://arxiv.org/abs/2107.06499' },
  refinedweb: { label: 'Penedo et al., The RefinedWeb Dataset for Falcon LLM (arXiv 2306.01116)', url: 'https://arxiv.org/abs/2306.01116' },
};

export const WORK = {
  lead: 'Use this when you build a pre-training text set from web pages, or check one you were given, and want to remove repeats without comparing every pair.',
  rows: [
    { want: 'Measure the repeats before you remove any.', do: 'Run exact matching on whole documents first, then a near-duplicate pass on a sample, and count the clusters and the biggest cluster.', check: 'Print the cluster size distribution; a few giant clusters (licences, boilerplate, spam) are normal.' },
    { want: 'Pick MinHash settings on purpose.', do: 'Choose the shingle size, the number of buckets and the hashes per bucket, then plot the chance of a match against the real similarity with the formula in step six.', check: 'The curve should cross one half near the similarity you want to catch; check it with pairs you made by editing a document.' },
    { want: 'Decide the scope of the comparison.', do: 'Test deduplicating each crawl alone against deduplicating everything together, by training small models on each and on the removed text.', check: 'Compare the kept text and the removed text on the same benchmarks, not only the kept text against a baseline.' },
    { want: 'Clean the junk with simple rules first.', do: 'Apply one filter at a time to a base set and train a small model on each result, as the FineWeb authors did.', check: 'Record the share of tokens each filter removes next to its benchmark change.' },
  ],
};

export const DEEPER = [
  { title: 'FineWeb: the filters and deduplication ablations', url: SOURCES.fineweb.url, why: 'Every choice in a web-scale pipeline tested with small training runs, including why deduplicating everything together hurt.' },
  { title: 'Deduplicating Training Data Makes Language Models Better', url: SOURCES.lee.url, why: 'The suffix-array and MinHash methods, how many near-duplicates real datasets hold, and how much text leaks between train and validation sets.' },
  { title: 'The RefinedWeb Dataset for Falcon LLM', url: SOURCES.refinedweb.url, why: 'The stricter MinHash setting with thousands of hashes and its match-probability formula, and the pipeline order.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `Why can you not compare every pair of documents on a web-scale set?`,
      a: `The number of pairs grows with the square: ${FORMULA.pairs}. For ${EXPR.scale} (our assumption) that is about ${sci(s.bigPairs)} pairs; at one microsecond each (also our assumption) it is about ${fmtInt(Math.round(s.years))} years on one core (our arithmetic).` },
    { q: 'What does a MinHash value tell you about two documents?',
      a: `For one hash function, the chance that two documents have the same minimum equals their Jaccard similarity (${FORMULA.jaccard}). In our toy, one pair with real similarity ${f3(s.probeJ)} had equal minimums on ${s.agree} of ${FW.hashes} hash functions, a share of ${f3(s.agreeFrac)}.` },
    { q: `FineWeb splits ${FW.hashes} hashes into ${FW.bands} buckets of ${FW.rows}. Why not call two documents duplicates when only one hash matches?`,
      a: `One hash matches too often by chance for pairs that are not very similar. Requiring all ${FW.rows} hashes of a bucket to match (chance ${FORMULA.one}) is strict, and having ${FW.bands} buckets gives a pair ${FW.bands} tries: ${FORMULA.band}. At similarity ${f2(0.75)} that is ${f2(s.p75fw)}; at ${f2(0.5)} it is ${f2(s.at(0.5).fw)}.` },
    { q: 'In our toy run, what did the buckets save, and what did they miss?',
      a: `Brute force needs ${fmtInt(s.pairs)} pair comparisons; the buckets listed ${fmtInt(s.cand)} candidate pairs. Of ${s.truth} real near-duplicate pairs they found ${s.found}; one real pair was missed, and no pair below the line was listed.` },
    { q: 'FineWeb deduplicated each crawl on its own, not all crawls together. Why?',
      a: `On the oldest crawl they tested, global deduplication kept only ${GLOBAL.keptPct}% of it, and that kept part was worse than the ${GLOBAL.removedPct}% it removed. Deduplicating each crawl alone matched RefinedWeb's results.` },
  ];
}
