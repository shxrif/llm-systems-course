// Lesson 5.43: routing across replicas. Every fact comes from ./math.js; no number is typed here
// (tests/check-routing.mjs fails if one is).
import {
  story, quiz, say, SIM, SCENES, SGLANG, BOUNDED, BETAS, M32, EXPR, FORMULA, CMD, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtGB, fmtC, pct, times, wait,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), R = s.runs, J = s.join, F = s.five;
const [SMALL, BIG, HOT, BOTH] = SCENES;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (sees, hits, load) => ({ sees: metric(sees, 'router sees'), hits: metric(hits, 'cache hits'), load: metric(load, 'busiest copy') });
const hit = (sc, k) => pct(R[sc][k].hit);
const util = (sc, k) => pct(R[sc][k].util);
const wt = (sc, k) => wait(R[sc][k]);
const row3 = (name, sc, k, c2, c3) => [name, c2(R[sc][k]), c3(R[sc][k])];

const steps = [
  {
    short: 'The question', chapter: 'problem', title: `${SIM.replicas} copies, one long prompt`,
    body: [
      `<p>Lesson 5.23 showed that an engine keeps the K and V of a prompt start it has seen, so the next request with the same start skips that work. Now run ${SIM.replicas} copies (<b>replicas</b>) of Qwen3-8B, one per H100, with vLLM ${VERSION}, behind one address. Many requests begin with the same ${fmtInt(SIM.prefix)}-token system prompt. Which copy should get the next one?</p>`,
      `<p>The catch is in vLLM's own docs: "${say('ownCache')}" A copy that has never seen the prompt computes all of it; a copy that has seen it computes only the new part. A <b>router</b> (a small service in front of the copies that picks one for each request) makes the choice.</p>`,
      `<p>It is a trade. Always sending a prompt to the copy that holds it gives the most hits, but a popular prompt can pile up on one copy while the others sit idle. Spreading evenly never overloads anyone, but a copy may have to compute starts that another copy already holds. The plan's question: how do you keep cache hits without overloading one copy?</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading of the answer: follow the cache, but stop following it when that copy is much busier than the rest.' },
    changes: [['+', 'a router in front of the copies']], metrics: chips('—', 'the goal', 'the limit'),
    scene: () => textCard(`${SIM.replicas} copies, one address`, [
      'a request with a shared start',
      'the router picks a copy',
      'hit: only the new tokens',
      'miss: the whole prompt',
    ], 'who gets it?'),
  },
  {
    short: 'What it sees', chapter: 'concept', title: 'What a router can see',
    body: [
      `<p>A router knows more or less about the copies behind it. From least to most: nothing (round robin: one after another); request counts (least load: the copy with the fewest requests in it); token counts (how much prompt work is waiting); a guess about the caches; the real caches.</p>`,
      `<p>Counting requests misleads, because requests differ: in our toy a request that misses costs ${times(s.missX, 0)} the prefill work of one that hits (${EXPR.miss} s against ${EXPR.hit} s). Real routers count work. SGLang's default policy "${say('sglangTwo')}" and, for plain and prefill engines, compares estimated prefill queue time and waiting uncached prompt tokens before request counts. vLLM's docs say its own balancing between engines is queue-based: "${say('dpBalance')}" The cache is not in it yet: "${say('dpFuture')}"</p>`,
      `<p>Knowing the caches comes in two forms in llm-d. The <b>approximate</b> form keeps a list in the router: "${say('approxIndex')}" Its docs name the cost: "${say('approxDiverge')}". The <b>precise</b> form has the engines report: they emit events "${say('preciseEvents')}" So the router knows nothing, guesses, or is told. Our toy gives it the truth, the best case (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count work, not requests, and know where your router gets its cache information.' },
    changes: [['+', 'five levels of knowledge']], metrics: chips('five levels', '—', '—'),
    scene: () => tableCard('What the router knows', [['it sees', 14, 'start'], ['example', 406, 'end']], [
      ['nothing', 'round robin'],
      ['request counts', 'least load'],
      ['token counts', 'SGLang default'],
      ['a guess', 'llm-d approximate'],
      ['the real caches', 'llm-d precise'],
    ], 'more seen, more done', 4),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'A small model of the fleet',
    body: [
      `<p>To see the trade, we built a small model of ${SIM.replicas} copies. It is a model, not a measurement: nothing here ran on a GPU or through a real router, and every number is our own arithmetic.</p>`,
      `<p>The rules are our choices. A prompt is a shared start of ${fmtInt(SIM.prefix)} tokens plus ${SIM.uniq} tokens of its own. A copy that holds the start prefills ${SIM.uniq} tokens in ${fmtMs(s.hitS)} (${EXPR.hit} s); a copy that does not prefills ${fmtInt(SIM.prefix + SIM.uniq)} tokens in ${fmtMs(s.missS)}. We chose a prefill speed of ${fmtInt(SIM.rate)} tokens per second, ${pct(s.ratePct, 0)} of a floor by our model of ${fmtInt(s.floorTps)} tokens per second (two multiplications per stored weight per token, over the card's dense BF16 speed; lesson 5.12). Each copy has one first-come-first-served prefill queue; decode is not modelled. Requests arrive at random, and some prompts are common while many are rare (a prompt's weight is one over its rank). Each cache holds whole prompt starts, the least recently used going first. The router knows every cache exactly. Each run is ${fmtInt(SIM.n)} requests with fixed random numbers.</p>`,
      `<p>How many starts fit? The card's memory after the weights (${EXPR.pool}) leaves ${fmtGB(s.pool)}; at ${fmtInt(s.per)} bytes of K and V per token (lesson 5.7) that is at most ${fmtInt(Math.round(s.poolTokens))} tokens, so ${s.cap} starts of ${fmtInt(SIM.prefix)} tokens. It is an upper bound: no room is kept for working memory (as in lesson 5.24).</p>`,
      `<p>Why not one big copy? A bigger model leaves less room for the cache. ${M32.name} has ${fmtGB(M32.weightBytes)} of weights; on one H100 the same arithmetic leaves ${fmtGB(s.q32.pool)}, which is ${s.q32.prefixes} starts at ${fmtInt(s.q32.per)} bytes per token. So a ${M32.name} copy is often two GPUs (tensor parallel, lesson 5.38), leaving ${fmtGB(s.q32.tp2Pool)}, ${s.q32.tp2Prefixes} starts. The router sees each such pair as one replica.</p>`,
    ],
    callout: { kind: 'warn', text: 'A toy shows the shape of the trade, not the numbers of your fleet: measure yours.' },
    changes: [['+', `${s.cap} prompt starts per cache`]], metrics: chips('every cache', '—', '—'),
    scene: () => tableCard('The toy', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['copies', String(SIM.replicas)],
      ['starts per cache', String(s.cap)],
      ['prefill on a hit', fmtMs(s.hitS)],
      ['prefill on a miss', fmtMs(s.missS)],
    ], 'a model, not a run', 1),
  },
  {
    short: 'Everything fits', chapter: 'concept', title: 'When every prompt fits, round robin is fine',
    body: [
      `<p>First case: ${SMALL.K} different starts, all of which fit in every cache, ${SMALL.lam} requests per second. Each copy computes each start once and then hits. Round robin hit ${hit('small', 'rr')} of the time with the busiest copy ${util('small', 'rr')} busy; prefix hash hit ${hit('small', 'hash')} with the busiest copy ${util('small', 'hash')} busy. Hashing gains a sliver of hits and pays in load: the owners of popular prompts get more traffic.</p>`,
      `<p>By hand: ${F.requests} requests with one prompt, ${SIM.replicas} copies, round robin, a cache that holds the prompt. Each copy misses once, so ${F.misses} misses and ${F.hits} hits: ${pct(F.hitShare, 0)}, against ${pct(F.oneShare, 0)} on one copy. For ${F.prompts} prompts, round robin makes ${F.rrFirst} first computations and perfect affinity ${F.affFirst}, which saves ${pct(F.saved, 0)} of the first computations and nothing after them (our arithmetic).</p>`,
      `<p>So "round robin wastes the cache" is not a law. It is true only when the caches are too small for the traffic, which is the next step.</p>`,
    ],
    callout: { kind: 'insight', text: 'If every prompt start fits in every cache, the router barely changes the hit rate.' },
    changes: [['~', 'hits equal, load uneven']], metrics: chips('request counts', hit('small', 'rr'), util('small', 'rr')),
    scene: () => tableCard(`${SMALL.K} starts, all fit (toy)`, [['rule', 14, 'start'], ['hits', 290, 'end'], ['busiest', 406, 'end']], [
      row3('round robin', 'small', 'rr', (r) => pct(r.hit), (r) => pct(r.util)),
      row3('least load', 'small', 'least', (r) => pct(r.hit), (r) => pct(r.util)),
      row3('prefix hash', 'small', 'hash', (r) => pct(r.hit), (r) => pct(r.util)),
      row3('hash ring', 'small', 'ring', (r) => pct(r.hit), (r) => pct(r.util)),
    ], 'hits are the same', 0),
  },
  {
    short: 'Too many prompts', chapter: 'concept', title: 'When the catalogue is bigger than the cache',
    body: [
      `<p>Now ${fmtInt(s.bigK)} different starts, and only ${s.cap} fit in a copy (${pct(s.fitShare)} of them). Round robin sends every start to every copy in turn, so each copy would need room for all ${fmtInt(s.bigK)}. It hit ${hit('big', 'rr')} of the time, the busiest copy was ${util('big', 'rr')} busy, and the p99 wait (the wait that nearly all requests beat, lesson 5.4) was ${wt('big', 'rr')}. Least load did the same: ${hit('big', 'least')} hits, ${util('big', 'least')} busy.</p>`,
      `<p>Misses are what fill the queue: a miss takes ${times(s.missX, 0)} the prefill work of a hit, so a lower hit rate means more work for the same traffic. Longer runs make it worse: a copy busy for ${pct(SIM.unstable, 0)} or more of the run never catches up, so its wait keeps growing with the run length. Where that happens we write "unstable" instead of a number (our reading).</p>`,
      `<p>Prefix hash gives each copy about ${fmtInt(s.perReplica)} different starts instead of all ${fmtInt(s.bigK)}: ${hit('big', 'hash')} hits, the busiest copy ${util('big', 'hash')} busy. The cache is the same size; the traffic it sees is narrower.</p>`,
    ],
    callout: { kind: 'insight', text: 'Spreading a big catalogue makes every copy miss, and misses are what fill the queue.' },
    changes: [['-', `hits ${hit('big', 'rr')} to ${hit('big', 'hash')} by choosing an owner`]], metrics: chips('request counts', hit('big', 'rr'), util('big', 'rr')),
    scene: () => barsCard(`${fmtInt(s.bigK)} starts: cache hits (toy)`, [
      { label: 'round robin', v: R.big.rr.hit, text: hit('big', 'rr'), color: COL.changed },
      { label: 'least load', v: R.big.least.hit, text: hit('big', 'least'), color: COL.changed },
      { label: 'prefix hash', v: R.big.hash.hit, text: hit('big', 'hash'), color: COL.hit },
      { label: 'hash ring', v: R.big.ring.hit, text: hit('big', 'ring'), color: COL.hit },
    ], 'spreading loses hits'),
  },
  {
    short: 'Send to owner', chapter: 'concept', title: 'Give each prompt start an owner',
    body: [
      `<p>The simplest rule is ${raw(FORMULA.mod)}: the same start always lands on the same copy. Real routers are more careful, because the whole prompt includes the question that differs each time. They cut the prompt into blocks and hash the blocks in a chain, as the engines do (lesson 5.23). AIBrix describes it: "${say('hashChain')}" So two prompts that share a start share the owner of that start, whatever follows.</p>`,
      `<p>The results on ${fmtInt(s.bigK)} starts: round robin ${hit('big', 'rr')} hits and ${util('big', 'rr')} busy; prefix hash ${hit('big', 'hash')} and ${util('big', 'hash')}; hash ring ${hit('big', 'ring')} and ${util('big', 'ring')}. The hit rate is still not full, because ${fmtInt(s.perReplica)} starts per copy are still more than the ${s.cap} that fit (our arithmetic).</p>`,
      `<p>The ring is another way to pick the owner. It is worth its own step, because of what happens when a copy joins.</p>`,
    ],
    callout: { kind: 'tip', text: 'Hash blocks of the prompt start in a chain, so a shared start finds its owner whatever follows.' },
    changes: [['+', 'one owner per prompt start']], metrics: chips('prefix blocks', hit('big', 'hash'), util('big', 'hash')),
    scene: () => tableCard(`${fmtInt(s.bigK)} starts (toy)`, [['rule', 14, 'start'], ['hits', 290, 'end'], ['busiest', 406, 'end']], [
      row3('round robin', 'big', 'rr', (r) => pct(r.hit), (r) => pct(r.util)),
      row3('prefix hash', 'big', 'hash', (r) => pct(r.hit), (r) => pct(r.util)),
      row3('hash ring', 'big', 'ring', (r) => pct(r.hit), (r) => pct(r.util)),
    ], 'owners keep hits', 1),
  },
  {
    short: 'A copy joins', chapter: 'concept', title: 'A new copy: hash mod N against a ring',
    body: [
      `<p>On a <b>ring</b>, each copy is placed at ${SIM.vnodes} points on a circle (a hash of the copy and the point number). A prompt start goes to the first point clockwise from its own hash. A new copy only takes the arcs next to its new points.</p>`,
      `<p>Our run on ${fmtInt(SIM.keys)} starts when the fleet grows from ${J.from} to ${J.to} copies: ${raw(FORMULA.mod)} changes the owner of ${pct(J.mod)}; the ring, ${pct(J.ring)}. The fair share is one in ${J.to}, ${pct(J.ideal, 0)}. Each start that moves is a cold cache on its new owner, a burst of misses just when traffic may be high.</p>`,
      `<p>The bounded-loads paper (Mirrokni, Thorup, Zadimoghaddam) proves this for rings with a load cap: when a server joins, "${say('moves')}" the best possible. We did not re-derive its bound.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use a ring, not hash mod N, so a joining copy takes about its fair share and no more.' },
    changes: [['-', `${pct(J.mod, 0)} of owners change to ${pct(J.ring, 0)}`]], metrics: chips('a ring', '—', '—'),
    scene: () => barsCard(`Owners that change, ${J.from} to ${J.to} copies`, [
      { label: 'hash mod N', v: J.mod, text: pct(J.mod), color: COL.changed },
      { label: 'ring', v: J.ring, text: pct(J.ring), color: COL.hit },
      { label: 'fair share', v: J.ideal, text: pct(J.ideal), color: COL.own },
    ], 'a ring moves little'),
  },
  {
    short: 'A hot prompt', chapter: 'concept', title: 'One popular prompt overloads its owner',
    body: [
      `<p>Now ${HOT.K} starts, which all fit, but one is ${pct(s.hotShare, 0)} of the traffic, like a popular system prompt, at ${HOT.lam} requests per second. Round robin: the busiest copy ${util('hot', 'rr')} busy, p99 wait ${wt('hot', 'rr')}. Prefix hash: the owner of the hot start gets ${times(R.hot.hash.share)} the mean share, is ${util('hot', 'hash')} busy, and its wait is ${wt('hot', 'hash')}. The ring: ${times(R.hot.ring.share)}, ${util('hot', 'ring')} busy, ${wt('hot', 'ring')}.</p>`,
      `<p>Both sides show up in the docs. llm-d's scheduler: with the best-score rule, "${say('hotspot')}" production-stack: with plain cache routing, "${say('hotInstance')}" Picking at random in proportion to the cache score is no cure either: "${say('dilutes')}"</p>`,
      `<p>So the rule needs two parts: follow the cache, and a limit on how far to follow.</p>`,
    ],
    callout: { kind: 'warn', text: 'Hashing and rings balance prompts, not load: one popular prompt melts its owner.' },
    changes: [['-', `owner ${util('hot', 'hash')} busy, wait ${wt('hot', 'hash')}`]], metrics: chips('prefix blocks', hit('hot', 'hash'), util('hot', 'hash')),
    scene: () => barsCard('Busiest copy, one hot prompt (toy)', [
      { label: 'round robin', v: R.hot.rr.util, text: util('hot', 'rr'), color: COL.hit },
      { label: 'least load', v: R.hot.least.util, text: util('hot', 'least'), color: COL.hit },
      { label: 'prefix hash', v: R.hot.hash.util, text: util('hot', 'hash'), color: COL.changed },
      { label: 'hash ring', v: R.hot.ring.util, text: util('hot', 'ring'), color: COL.changed },
    ], 'the owner melts'),
  },
  {
    short: 'The cap', chapter: 'concept', title: 'Follow the ring, but cap the load',
    body: [
      `<p>Bounded loads: walk the ring as before, but skip a copy that is already full. The cap is ${raw(FORMULA.bound)}, with m requests in the system, n copies and c a slack factor above one. The paper allows no load above it, "${say('capacity')}" Example: ${raw(EXPR.bound)} = ${s.bound.cap} requests per copy, against an even ${s.bound.even}.</p>`,
      `<p>In our toy with c = ${fmtC(BOUNDED[0])} and ${fmtC(BOUNDED[1])}: the hot-prompt run's busiest copy is ${util('hot', 'b0')} and ${util('hot', 'b1')} busy (plain hash: ${util('hot', 'hash')}), with hits ${hit('hot', 'b0')} and ${hit('hot', 'b1')}. On the many-starts run, hits are ${hit('big', 'b0')} and ${hit('big', 'b1')} against ${hit('big', 'hash')} for plain hash. A lower c evens the load and costs hits. AIBrix's docs say the same: "${say('abxCap')}"</p>`,
      `<p>Two cautions (our reading). The paper counts balls in bins, one number per client, not tokens, and its servers have no cache to evict. Routers use the idea with running requests or tokens: when its prefix-cache strategy runs on its own, AIBrix skips matched pods above ${raw(FORMULA.abx)} running requests, with c from ${raw(CMD.cap)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'A load cap repairs the hot prompt and keeps almost all the hits.' },
    changes: [['+', `cap ${FORMULA.bound}`]], metrics: chips('a guess plus a cap', hit('hot', 'b0'), util('hot', 'b0')),
    scene: () => tableCard('A cap on the ring (toy)', [['rule', 14, 'start'], ['hits, many', 270, 'end'], ['busiest, hot', 406, 'end']], [
      ['prefix hash', hit('big', 'hash'), util('hot', 'hash')],
      [`bounded c=${fmtC(BOUNDED[0])}`, hit('big', 'b0'), util('hot', 'b0')],
      [`bounded c=${fmtC(BOUNDED[1])}`, hit('big', 'b1'), util('hot', 'b1')],
    ], 'cap the pull', 1),
  },
  {
    short: 'A score', chapter: 'concept', title: 'Or a score: cache benefit minus load',
    body: [
      `<p>The vLLM production-stack's load-aware routing scores every copy: ${raw(say('score'))}, with ${raw(say('relLoad'))}. It picks the highest score. "${say('fleetMean')}" so, our reading, one beta means much the same on different hardware. Its docs give the aim: "${say('coldIdle')}"</p>`,
      `<p>Our toy uses in-flight requests as the load. On the hot-prompt run, beta ${fmtC(BETAS[0])} lets the cache win almost every time: the busiest copy is ${util('hot', 's0')} busy, wait ${wt('hot', 's0')}, no better than plain hash. Beta ${fmtC(BETAS[1])}: ${util('hot', 's1')} busy, p99 wait ${wt('hot', 's1')}. Beta ${fmtC(BETAS[2])}: ${util('hot', 's2')} busy, ${wt('hot', 's2')}. Hits stay at ${hit('hot', 's2')} or more.</p>`,
      `<p>On the many-starts run the same dial trades hits for load: ${hit('big', 's0')}, ${hit('big', 's1')} and ${hit('big', 's2')} hits for beta ${fmtC(BETAS[0])}, ${fmtC(BETAS[1])} and ${fmtC(BETAS[2])}. Every router has such a dial; none has a right value for all traffic. The score also reaches a different place than a ring: it can send a request to a copy that holds nothing.</p>`,
    ],
    callout: { kind: 'tip', text: 'Set the load weight from a replay of your own traffic: too low is plain hashing, too high is round robin.' },
    changes: [['~', 'beta decides how far to follow the cache']], metrics: chips('matched share, load', hit('hot', 's1'), util('hot', 's1')),
    scene: () => tableCard('Hot prompt, by beta (toy)', [['rule', 14, 'start'], ['busiest', 290, 'end'], ['p99 wait', 406, 'end']], [
      row3('prefix hash', 'hot', 'hash', (r) => pct(r.util), (r) => wait(r)),
      row3(`beta ${fmtC(BETAS[0])}`, 'hot', 's0', (r) => pct(r.util), (r) => wait(r)),
      row3(`beta ${fmtC(BETAS[1])}`, 'hot', 's1', (r) => pct(r.util), (r) => wait(r)),
      row3(`beta ${fmtC(BETAS[2])}`, 'hot', 's2', (r) => pct(r.util), (r) => wait(r)),
    ], 'the dial is the cap', 2),
  },
  {
    short: 'Real routers', chapter: 'concept', title: 'The same two parts in every router',
    body: [
      `<p>Every router we read has something that follows the cache and something that stops it. <b>production-stack</b>: the score above. Its README at the commit we saved still lists "${say('wip')}" while its docs describe prefix-aware and load-aware routing; we did not read the router's code, so we read the docs as ahead of the README (our reading). <b>llm-d</b>: a filter keeps the copies that hold the prefix, and "${say('gate')}" The gate compares estimated waiting time (${raw(CMD.gate)}); on the precise path the guide describes "${say('fallback')}" a peak throughput that you measure for your model and GPU.</p>`,
      `<p><b>SGLang</b>: ${raw(CMD.cacheAware)} "${say('sglangCache')}"; with ${raw(CMD.affinity)}: "${say('sglangSwitch')}" ${raw(FORMULA.sglang)} ${say('sglangDefaults')}. Our toy's "sglang rule" uses factor ${SGLANG.factor} and gap ${SGLANG.gapRequests} requests on running requests: ${hit('hot', 'sgl')} hits and ${util('hot', 'sgl')} busy on the hot-prompt run, p99 wait ${wt('hot', 'sgl')}.</p>`,
      `<p><b>Dynamo</b>: ${raw(FORMULA.dyn)}; cache overlap lowers the prefill term, active load raises the others. "${say('dynPick')}" <b>AIBrix</b>: the block chain from the owner step, and the load cap from the bounded-loads step.</p>`,
      `<p>Vendors publish large gains over round robin, on their own hardware and traffic. We do not quote them: they are not our setup. Replay your traffic.</p>`,
    ],
    callout: { kind: 'insight', text: 'Every router has a dial for how much extra load a cache hit is worth: find it and set it from a replay.' },
    changes: [['+', 'follow the cache, cap the load']], metrics: chips('varies by router', hit('hot', 'sgl'), util('hot', 'sgl')),
    scene: () => tableCard('What each router follows', [['router', 14, 'start'], ['follows', 190, 'start'], ['capped by', 406, 'end']], [
      ['vLLM balancer', 'queues', 'no cache yet'],
      ['production-stack', 'score', 'beta'],
      ['llm-d', 'matched blocks', 'TTFT gate'],
      ['SGLang', 'longest prefix', 'factor and gap'],
      ['Dynamo', 'lowest cost', 'load terms'],
      ['AIBrix', 'prefix match', 'load cap'],
    ], 'follow, then cap', 2),
  },
  {
    short: 'The router', chapter: 'concept', title: 'The router is part of the fleet too',
    body: [
      `<p>Keep one active router, or share its counts. llm-d's precise guide runs a single router replica, because the in-flight token counts are local to each router process, "${say('oneRouter')}" The index has a start-up trouble too: "${say('lateStart')}" So a restarted router has a partly empty picture of the caches until it catches up (our reading).</p>`,
      `<p>Caches can also be shared between copies. LMCache describes the default: "${say('lmShare')}" Its peer-to-peer mode is one such layer. So "prefix caching works within one copy" is true of the default engine, and a shared layer changes it.</p>`,
      `<p>Keeping a conversation on one copy is another route: production-stack has session routing by a header (${raw(CMD.session)}), SGLang has a session-aware policy keyed on ${raw(CMD.sessionHeader)}. Hugging Face's TGI docs add a caution: "${say('sticky')}"</p>`,
      `<p>What the router does when a copy is sick or leaving: lesson 5.44. Adding copies and cold starts: 5.45; the platform that runs the router: 5.45a; routing by LoRA adapter: 5.46. Routing between prefill and decode pools: lesson 5.41.</p>`,
    ],
    callout: { kind: 'warn', text: 'A router that keeps cache state is itself state: one active copy, and a slow start after a restart.' },
    changes: [['+', 'one router, one index']], metrics: chips('its own index', '—', '—'),
    scene: () => textCard('The router keeps state', [
      'a count of load per copy',
      'a picture of every cache',
      'one active router',
      'a slow start after a restart',
    ], 'it needs care too'),
  },
  {
    short: 'The answer', chapter: 'result', title: 'Follow the cache, cap the load',
    body: [
      `<p>The answer to the plan's question, from our toy and the routers we read: send a request to the copy that holds its prefix, but only while that copy is not much busier than the others. The size of "much busier" is a dial, and every router has one.</p>`,
      `<p>On many starts with one hot prompt (${fmtInt(BOTH.K)} starts, ${pct(BOTH.hot, 0)} hot, ${BOTH.lam} requests per second), round robin hit ${hit('both', 'rr')} with p99 wait ${wt('both', 'rr')}; prefix hash hit ${hit('both', 'hash')} but its busiest copy had ${times(R.both.hash.share)} the mean share and p99 wait ${wt('both', 'hash')}; the score with beta ${fmtC(BETAS[1])} hit ${hit('both', 's1')}, with ${times(R.both.s1.share)} the mean share and p99 wait ${wt('both', 's1')}. A model, not a GPU run, on our assumptions.</p>`,
      `<p>What we did not do: run any real router, measure on a GPU, give the router a wrong picture of the caches, or model multi-turn chats. Next: bad copies and draining (lesson 5.44).</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure the hit rate per copy, the busiest copy and the slow tail on a replay of your own traffic.' },
    changes: [['+', 'hits and load together']], metrics: chips('follow, then cap', hit('both', 's1'), util('both', 's1')),
    scene: () => tableCard('Many starts, one hot prompt (toy)', [['rule', 14, 'start'], ['hits', 280, 'end'], ['p99 wait', 406, 'end']], [
      row3('round robin', 'both', 'rr', (r) => pct(r.hit), (r) => wait(r)),
      row3('prefix hash', 'both', 'hash', (r) => pct(r.hit), (r) => wait(r)),
      row3(`beta ${fmtC(BETAS[1])}`, 'both', 's1', (r) => pct(r.hit), (r) => wait(r)),
    ], 'hits and load', 2),
  },
];

export const lesson = {
  id: 'routing', number: '5.43', track: 'Track 5: Inference engineering', section: 'H. The fleet',
  title: 'Routing across replicas',
  summary: `How to send each request to a copy that already holds its prompt start without piling a popular prompt on one copy: a seeded toy of round robin, hashing and load caps, and the rules real routers use.`,
  minutes: 16, // reading time: our estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.44 Bad replicas and draining', nextHref: '#/5.44/1',
  metrics: [{ key: 'sees', label: 'Router sees' }, { key: 'hits', label: 'Cache hits' }, { key: 'load', label: 'Busiest copy' }],
  legend: [],
  goals: [
    { text: 'Why round robin fits small catalogues only', step: 5 },
    { text: 'Owners, rings and what a joining copy moves', step: 7 },
    { text: 'The hot-prompt failure and the load cap', step: 9 },
    { text: 'What real routers count and cap', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./routing.py', import.meta.url), 'The toy router in Python: four copies, the same random numbers as the page. Change the cache size, the load cap or the traffic and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/routing/math.js'),
  },
};
