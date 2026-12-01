// Lesson 2.18: cleaning web-scale data. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-cleaning-web-scale.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, FW, RW, LEE, GLOBAL, TERM_PCT, TOY, SCALE, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f2, f3, times, sci,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const years = fmtInt(Math.round(s.years));

const steps = [
  {
    short: 'The problem', chapter: 'problem', title: 'Web text is full of copies, and you cannot compare every pair',
    body: [
      `<p>A web crawl holds the same licence text, the same product page under many addresses, a news story copied to many sites. A model that trains on all of them spends compute on text it has already seen, and may memorise it. Lee et al. measured it in C4 (a cleaned web crawl): "${say('leeC4')}", "${say('leeMax')}". Their near-duplicate count: ${LEE.c4Pct.toFixed(2)}% of C4 training examples have a near-copy in the training set.</p>`,
      `<p>The obvious fix is to compare every document with every other one. With n documents that is ${FORMULA.pairs} pairs. Lee et al. call this "${say('leeQuad')}". A round example (ours, not any real dataset): ${EXPR.scale} and one microsecond per comparison gives about ${sci(s.bigPairs)} pairs and ${years} years on one core (our arithmetic).</p>`,
      `<p>So the question of this lesson: how do you find the copies without looking at every pair? The answer has two halves: cheap rules for junk, and a fingerprint trick (MinHash) for near-copies. We follow both on a toy corpus of ${s.n} made-up documents, ${TOY.copies} of them copies of others with some words changed. Real scale, for reference: ${say('fwSize')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'The number of pairs grows with the square of the number of documents; the fix is to never form most pairs.' },
    changes: [['+', 'goal: find copies without all pairs']], metrics: chips('before training', 'grows with the square', 'a plan, not a result'),
    scene: () => tableCard('Brute force, our example', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['documents', fmtInt(SCALE.docs)],
      ['pairs', sci(s.bigPairs)],
      ['per pair', `${SCALE.pairUs} µs`],
      ['years on one core', years],
    ], `${years} years`, 3),
  },
  {
    short: 'Junk first', chapter: 'concept', title: 'Throw out junk with simple rules',
    body: [
      `<p>Before copies, remove what is not text worth learning from: menus, ads, pages with no sentences. FineWeb's authors pulled the text out of the raw crawl files with "${say('fwTraf')}" and then ran filters (rules that look at one document and decide to keep or drop it).</p>`,
      `<p>They chose filters by testing. "${say('fwEmp')}": each rule was tried by training a small model on the result and comparing scores. One example from their tests: "${say('fwTerm')}". A rule that drops nearly a third of all tokens can still be worth it, if the model trained on what is left does better.</p>`,
      `<p>Our reading: these filters scale because each one reads a single document. They need no comparison with any other, so the work grows in step with the data. Duplicates are different: a copy is only a copy of something else, so finding them needs a trick.</p>`,
    ],
    callout: { kind: 'tip', text: 'Single-document rules are cheap; test each one by training a small model on its output.' },
    changes: [['-', `a filter can drop about ${TERM_PCT}% of tokens`]], metrics: chips('per document', 'one pass', `up to ${TERM_PCT}% dropped`),
    scene: () => textCard('Filters (FineWeb)', [
      'extract text from crawl files',
      'run rules on one document',
      'test each rule with a small model',
      'one rule dropped nearly a third',
    ], 'one document at a time'),
  },
  {
    short: 'Exact copies', chapter: 'concept', title: 'Exact copies are cheap to find',
    body: [
      `<p>If two documents are the same text, a hash of the text (a short number computed from it) is the same, so you group documents by hash and keep one per group. No pair is ever formed: one pass over the data. Earlier public datasets did this in pieces: one "${say('fwOscar')}", another "${say('fwC4')}" (the FineWeb paper's description of OSCAR and C4).</p>`,
      `<p>But web copies are rarely exact. Lee et al. show examples with "${say('leeNear')}": a date, a price, a changed name. In our toy, ${s.truth} pairs have a real similarity of at least ${f2(FW.target)} (step four defines it). A hash of the whole text finds ${s.exact} of them; ${s.nearOnly} differ by a few words and slip through.</p>`,
    ],
    callout: { kind: 'warn', text: 'Exact hashing is fast and safe, but misses copies with a few changed words.' },
    changes: [['+', `exact hash: ${s.exact} of ${s.truth} pairs`]], metrics: chips('whole text', 'one pass', `${s.exact} of ${s.truth} found`),
    scene: () => barsCard('Toy pairs a whole-text hash finds', [
      { label: 'exact copies', v: s.exact, text: fmtInt(s.exact), color: COL.hit },
      { label: 'with edits', v: s.nearOnly, text: fmtInt(s.nearOnly), color: COL.changed },
    ], 'it misses edited copies'),
  },
  {
    short: 'Shingles', chapter: 'concept', title: 'Measuring "nearly the same": shingles and Jaccard',
    body: [
      `<p>To say how alike two documents are, cut each into overlapping windows of ${FW.ngram} words (${CMD.sizes}; FineWeb's words, "${say('fwWord')}", see lesson 2.1 for tokens). Each window is a <b>shingle</b>; a document is the set of its shingles. The <b>Jaccard similarity</b> of two sets is ${raw(FORMULA.jaccard)}: one for identical sets, zero for sets with nothing in common.</p>`,
      `<p>One changed word spoils ${FW.ngram} shingles, because it sits in ${FW.ngram} windows. So similarity falls fast with edits. In our toy, copies of about ${s.avgLen.toFixed(0)} words (average), with different numbers of changed words per thousand:</p>`,
      `<p>${s.byRate.map((r) => `${r.pm} changes per thousand words: ${f2(r.mean)}`).join('; ')} (mean over ${s.byRate[0].n} pairs each, our arithmetic). Changing one word in twenty already leaves a similarity near ${f2(s.byRate[2].mean)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Jaccard counts shared windows, so a few edits cost more similarity than you would guess.' },
    changes: [['+', `${FW.ngram}-word windows as the unit`]], metrics: chips('per document', 'one set of windows', 'similarity, none to full'),
    scene: () => tableCard('Toy copies: edits and similarity', [['changes per thousand words', 14, 'start'], ['mean Jaccard', 406, 'end']], s.byRate.map((r) => [String(r.pm), f2(r.mean)]), 'edits cost similarity', 2),
  },
  {
    short: 'MinHash', chapter: 'concept', title: 'MinHash: a short fingerprint that keeps the similarity',
    body: [
      `<p>Comparing two big sets of shingles is slow. MinHash shrinks each document to a signature of ${FW.hashes} numbers. Take a hash function (it gives every shingle a pseudo-random score) and keep the smallest score among the document's shingles. FineWeb: "${say('fwSig')}".</p>`,
      `<p>Why it keeps the similarity (the standard argument): look at all shingles of the two documents together. The one with the smallest score is a random member of that union. Both documents hold the same minimum exactly when that member lies in both, which happens with chance shared ÷ union, the Jaccard similarity. So ${raw(FORMULA.minhash)}. Use ${FW.hashes} functions and the share of equal signature positions estimates the similarity.</p>`,
      `<p>In our toy: a pair with real similarity ${f3(s.probeJ)} agrees on ${s.agree} of ${FW.hashes} positions, ${f3(s.agreeFrac)}. Over all ${TOY.copies} copy pairs the average gap between the two is ${f3(s.gap)} (our arithmetic; our hash functions are the simple kind, a times x plus b modulo a prime).</p>`,
    ],
    callout: { kind: 'insight', text: 'Equal minimums happen with the chance equal to the similarity, so a signature stands in for the whole set.' },
    changes: [['+', `${FW.hashes} numbers per document`]], metrics: chips('per document', `${FW.hashes} per document`, `gap ${f3(s.gap)}`),
    scene: () => barsCard('One toy pair', [
      { label: 'real Jaccard', v: s.probeJ, text: f3(s.probeJ), color: COL.own },
      { label: 'signatures', v: s.agreeFrac, text: f3(s.agreeFrac), color: COL.hit },
    ], 'signature matches the set'),
  },
  {
    short: 'Buckets', chapter: 'concept', title: 'Buckets: documents that share a bucket become candidates',
    body: [
      `<p>A signature shrinks each document, but comparing every pair of signatures is still every pair. The trick is to group instead. FineWeb: "${say('fwMinhash')}", "${say('fwTarget')}". Rule: "${say('fwSame')}"</p>`,
      `<p>For a pair with similarity s, one bucket of ${FW.rows} hashes all match with chance ${raw(FORMULA.one)}; at least one of ${FW.bands} buckets matches with chance ${raw(FORMULA.band)}. This S-shaped curve is the filter's sharpness (our arithmetic, from the paper's formula in its appendix): ${s.curve.map((c) => `${f2(c.s)}: ${f2(c.fw)}`).join('; ')}.</p>`,
      `<p>The saving: a document is written into ${FW.bands} groups by key, then only documents in the same group are paired. Work grows with documents times buckets (${fmtInt(s.keys)} keys for ${EXPR.scale}), not with pairs. Pairs far apart in similarity almost never share a group.</p>`,
    ],
    callout: { kind: 'tip', text: `The curve ${FORMULA.band} sets what counts as near: low similarity is almost never matched, high is almost always.` },
    changes: [['+', `${EXPR.fw}: buckets times hashes`]], metrics: chips('after the signatures', `${fmtInt(s.keys)} keys`, `${f2(s.p75fw)} chance at ${f2(FW.target)}`),
    scene: () => tableCard('Chance a pair shares a bucket', [['similarity', 14, 'start'], ['one bucket', 250, 'end'], [`${FW.bands} buckets`, 406, 'end']], s.curve.map((c) => [f2(c.s), f3(c.one), f2(c.fw)]), 'the curve decides', 3),
  },
  {
    short: 'On the toy', chapter: 'concept', title: 'What the buckets did on our toy corpus',
    body: [
      `<p>Brute force on ${s.n} documents needs ${fmtInt(s.pairs)} pair comparisons. The buckets listed ${fmtInt(s.cand)} candidate pairs, ${times(s.pairsPerCand, 0)} fewer. Of the ${s.truth} real pairs with similarity at least ${f2(FW.target)} they found ${s.found}, and ${s.extra} of the listed pairs fell below that line (our arithmetic on our seeded corpus).</p>`,
      `<p>By edit level, with what the curve predicts from each pair's real similarity: ${s.byRate.map((r) => `${r.pm} changes: found ${r.found} of ${r.n}, predicted ${r.pred.toFixed(1)}`).join('; ')}. A copy with many changes has a low similarity, so it is not found and is not meant to be. Whether such a text should count as a duplicate is the threshold's choice.</p>`,
    ],
    callout: { kind: 'insight', text: 'The buckets turned the pair list into a short candidate list, and the curve predicted who would be found.' },
    changes: [['-', `${fmtInt(s.pairs)} pairs → ${fmtInt(s.cand)} candidates`]], metrics: chips('on the toy', `${fmtInt(s.cand)} candidate pairs`, `${s.found} of ${s.truth} found`),
    scene: () => tableCard('Found, by edit level', [['changes per thousand', 14, 'start'], ['found', 250, 'end'], ['predicted', 406, 'end']], s.byRate.map((r) => [String(r.pm), `${r.found} of ${r.n}`, r.pred.toFixed(1)]), 'curve matches the run', 2),
  },
  {
    short: 'Clusters', chapter: 'concept', title: 'Clusters: keep one document per group',
    body: [
      `<p>Candidate pairs form a graph. FineWeb: "${say('fwTrans')}". "${say('fwKeep')}" cluster.</p>`,
      `<p>Toy: ${s.cand} candidate pairs made clusters, and keeping the lowest-numbered document of each leaves ${s.kept} of ${s.n} documents (${s.removed} removed; FineWeb keeps a random one). Our reading: chaining can join documents that are not similar to each other directly, since A and C may both match B but not each other. The candidates are not re-checked against the real similarity in the paper's description.</p>`,
    ],
    callout: { kind: 'warn', text: 'Chains of matches can join documents that are not near each other; the threshold and the cluster rule go together.' },
    changes: [['-', `${s.n} → ${s.kept} documents`]], metrics: chips('after the buckets', 'one pass over pairs', `${s.removed} removed`),
    scene: () => barsCard('Toy documents', [
      { label: 'before', v: s.n, text: fmtInt(s.n), color: COL.own },
      { label: 'kept', v: s.kept, text: fmtInt(s.kept), color: COL.hit },
    ], `${s.removed} removed`),
  },
  {
    short: 'Stricter', chapter: 'concept', title: 'A sharper curve costs more hashes',
    body: [
      `<p>The RefinedWeb authors used a much longer signature: "${say('rwTotal')}", which FineWeb describes as "${say('fwRef')}". Our arithmetic with their formula ${raw(FORMULA.rw)}: ${s.curve.map((c) => `${f2(c.s)}: ${f2(c.rw)}`).join('; ')}. Their paper says ${pct(RW.p75, 0)} and ${pct(RW.p80, 1)} for similarity ${f2(s.curve[3].s)} and ${f2(s.curve[4].s)}; ours are ${pct(s.p75rw, 0)} and ${pct(s.p80rw, 1)}, the same up to the last digit.</p>`,
      `<p>Compare with FineWeb's ${FW.hashes} hashes: the longer one is steeper (a clearer line between near and not near) but needs about ${times(s.hashRatio, 0)} as many hashes. FineWeb says why they did not: "${say('fwCost')}". RefinedWeb tried a smaller setup too: "${say('rwLess')}" gave lower deduplication and worse models.</p>`,
      `<p>A reading note: RefinedWeb's appendix text says "${say('rwSlip')}", but its formula and ${pct(RW.p75, 0)} only work with ${RW.bands} buckets of ${RW.rows}, as FineWeb states. With the numbers swapped our arithmetic gives ${f2(s.curve[3].wrongRw)} at similarity ${f2(s.curve[3].s)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'More hashes make the cut-off sharper but cost compute and storage; pick the setting you can afford.' },
    changes: [['~', `${FW.hashes} → ${fmtInt(RW.hashes)} hashes`]], metrics: chips('signature size', `about ${times(s.hashRatio, 0)} the hashes`, 'a steeper curve'),
    scene: () => tableCard('Chance of a match', [['similarity', 14, 'start'], [`${FW.hashes} hashes`, 250, 'end'], [`${fmtInt(RW.hashes)} hashes`, 406, 'end']], s.curve.map((c) => [f2(c.s), f2(c.fw), f2(c.rw)]), 'sharper, but dearer', 3),
  },
  {
    short: 'Substrings', chapter: 'concept', title: 'Shared passages: exact substring matching',
    body: [
      `<p>MinHash judges whole documents. Two different pages can still share a long passage, such as a licence or a signature block. Lee et al.'s second method finds these: "${say('leeSub')}", with "${say('leeK')}" (tokens, lesson 2.1).</p>`,
      `<p>It uses a suffix array, a sorted list of every starting position in the text, so equal passages sit next to each other. It avoids all pairs, but the index is large: "${say('leeSA')}" (they note a suffix array is more memory-efficient than the alternative, a suffix tree). Our reading: this finds shared passages that a whole-document similarity would miss, because a short shared passage in two long documents gives a low Jaccard.</p>`,
    ],
    callout: { kind: 'insight', text: 'MinHash finds near-copy documents; substring matching finds shared passages inside different documents.' },
    changes: [['+', `repeats of ${LEE.k} tokens or more`]], metrics: chips('whole corpus', `${LEE.bytesPerToken} bytes per token`, 'removes passages'),
    scene: () => textCard('Two methods (Lee et al.)', [
      'MinHash: near-copy documents',
      'suffix array: shared passages',
      'both avoid comparing all pairs',
      'they find different repeats',
    ], 'two kinds of repeat'),
  },
  {
    short: 'Global?', chapter: 'concept', title: 'Deduplicate everything together, or crawl by crawl?',
    body: [
      `<p>FineWeb has ${FW.snapshots} crawls (snapshots). "${say('fwGlobal')}" It gave only a modest gain. They then checked the oldest crawl they tested: it kept "${say('fwKept31')}", and "${say('fwOlder')}".</p>`,
      `<p>So they deduplicated each crawl on its own instead: "${say('fwIndiv')}" Our reading: a page that appears in a newer crawl is removed from the older one; what is left in the old crawl is mostly what no later crawl repeats, and that can be the low-quality leftovers. It is one test on one crawl, with their settings and a small model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fewer duplicates is not the same as better data: test what you kept against what you removed.' },
    changes: [['~', 'per crawl, not global']], metrics: chips('scope of the match', `${GLOBAL.keptPct}% kept`, 'worse than the removed'),
    scene: () => barsCard('Oldest crawl, global (FineWeb)', [
      { label: 'kept', v: GLOBAL.keptPct, text: `${GLOBAL.keptPct}%`, color: COL.changed },
      { label: 'removed', v: GLOBAL.removedPct, text: `${GLOBAL.removedPct}%`, color: COL.hit },
    ], 'kept was the worse part'),
  },
  {
    short: 'The recipe', chapter: 'result', title: 'The order of work, and what each step costs',
    body: [
      `<p>Filters first, one document at a time, tested with small models. Exact hashes next: one pass. Then MinHash: a signature per document, ${FW.bands} bucket keys per document, group by key, cluster, keep one. Add substring matching if shared passages matter. Choose the scope (all crawls or each) by testing, not by default.</p>`,
      `<p>What it bought in our toy: ${fmtInt(s.pairs)} pairs became ${fmtInt(s.cand)} candidates, and ${s.found} of ${s.truth} real pairs were found. What it did not: copies with many edits, and it never checked whether the kept text is good. Next: how much of each source to train on (lesson 2.19). Finding test questions that leaked into training data uses the same tools (lesson 2.21).</p>`,
    ],
    callout: { kind: 'tip', text: 'Filter, hash, fingerprint, group, cluster, keep one, then test what you kept.' },
    changes: [['+', 'filter, hash, MinHash, cluster']], metrics: chips('data pipeline', 'no all-pairs step', `${s.found} of ${s.truth} found`),
    scene: () => textCard('Cleaning order', [
      'filters: one document',
      'exact hash: one pass',
      'MinHash buckets: candidates',
      'cluster, keep one',
    ], 'never form all pairs'),
  },
];

export const lesson = {
  id: 't2-cleaning-web-scale', number: '2.18', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Cleaning web-scale data',
  summary: 'How filters, exact hashes and MinHash buckets find junk and near-copies in web text without comparing every pair, with a seeded toy you can run.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.19 Mixing the training data', nextHref: '#/2.19/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why all-pairs comparison fails', step: 1 },
    { text: 'Jaccard and MinHash', step: 5 },
    { text: 'Buckets and the S-curve', step: 6 },
    { text: 'Global or per-crawl matching', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-cleaning-web-scale.py', import.meta.url), 'Builds the toy corpus, makes MinHash signatures, groups them into buckets and compares with brute force. Change the number of buckets or hashes per bucket and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-cleaning-web-scale/math.js'),
  },
};
