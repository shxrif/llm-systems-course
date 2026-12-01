// Lesson 10.10: context engineering. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-context-engineering.mjs fails if one is).
import {
  story, quiz, say, TOY, LIMIT, RES_MAX, CACHED_RATIO, STRATEGIES, SRC_NUMS, EXPR, FORMULA, CMD,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtGB, pct, times, tok,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const n0 = (x) => fmtInt(Math.round(x));
const name = (key) => STRATEGIES.find((x) => x.key === key);

const steps = [
  {
    short: 'The loop', chapter: 'problem', title: 'An agent re-reads its whole history on every call',
    body: [
      `<p>An agent is a model that calls tools in a loop (lesson 10.8): it writes a tool call, the tool returns text, both are added to the conversation, and the model is called again. The model sees only what is in its <b>context</b>. Anthropic's definition: "${say('ctxDef')}"</p>`,
      `<p>That context grows with every turn. To see how fast, we use a toy loop of our own, seeded and run by this lesson's code. Every size in it is an assumption, not a measurement. It starts with ${tok(TOY.system)} of system prompt and tool list, and ${tok(TOY.task)} for the task. Each turn adds a tool call of ${tok(TOY.out)} and a tool result of random size, from ${tok(TOY.resMin)} to ${tok(RES_MAX)}. The loop runs for at most ${TOY.turns} calls. The serving setup is the course's: Qwen3-8B on one H100 (Track 5), and the window limit is its configured ${fmtInt(LIMIT)} tokens.</p>`,
      `<p>The question: what does a growing context cost, what does it do to the answers, and how do you keep it useful?</p>`,
    ],
    callout: { kind: 'insight', text: 'The model knows only what is in the context, and left alone the context only grows.' },
    changes: [['+', 'a toy agent loop to measure']], metrics: chips('every call', 'the whole history', 'a prompt that grows'),
    scene: () => barsCard('Last call before the window is full', [
      { label: 'system, task', v: s.parts.fixed, text: n0(s.parts.fixed), color: COL.own },
      { label: 'tool calls', v: s.parts.calls, text: n0(s.parts.calls), color: COL.mixed },
      { label: 'tool results', v: s.parts.results, text: n0(s.parts.results), color: COL.changed },
    ], 'results fill it'),
  },
  {
    short: 'What is in it', chapter: 'concept', title: 'What fills a context',
    body: [
      `<p>The system prompt and the tool descriptions come first. Then the history: the user's messages, the model's own text, its tool calls, and the tool results. Anything else the agent pulls in, such as retrieved passages or notes, lands in the same place. Anthropic names the job: "${say('engDef')}"</p>`,
      `<p>In our toy, tool results are ${pct(s.a.resShare)} of the last call before the window fills (by construction of our sizes). Real agents differ, but Manus, a product team, lists the same first pain point: "${say('observations')}" when an agent reads web pages or PDFs.</p>`,
      `<p>This is why "context engineering" is more than prompt writing. A prompt is written once. The context is rebuilt by a program at every call, from a growing pile of possible content, and someone has to decide what goes in.</p>`,
    ],
    callout: { kind: 'tip', text: 'Look at which part of your own agent\'s context is largest. Usually it is tool output, not the prompt.' },
    changes: [['+', 'every part is chosen by code']], metrics: chips('the prompt builder', 'tokens per call', 'what the model sees'),
    scene: () => textCard('Parts of a context', [
      'system prompt and tool list',
      'the conversation so far',
      'tool calls and their results',
      'notes or passages pulled in',
    ], 'someone chooses these'),
  },
  {
    short: 'Re-reading', chapter: 'concept', title: 'Each call sends everything again',
    body: [
      `<p>The model has no memory between calls. To continue, you send the whole history again. So the work per call grows with the length of the run, even though each turn adds little. Manus reports for its agent: "${say('manusRatio')}" So the agent reads far more than it writes.</p>`,
      `<p>An engine can avoid recomputing the unchanged start. vLLM's docs: "${say('apc')}" (lesson 5.23). Hosted APIs do the same: Anthropic's docs describe a cache entry as "${say('hash')}". Only a prefix (the start of the prompt) that is identical from the first token is reused.</p>`,
      `<p>Our toy, with an ideal cache that serves every unchanged token from the start, the model's own earlier text included: over ${s.a.turns} calls the loop sent ${fmtInt(s.a.sent)} tokens, and only ${fmtInt(s.a.fresh)} were fresh, new since the last call. ${FORMULA.reread} = ${times(s.reread)}. A cached token is cheaper. For Claude Sonnet, Manus's post gives "${say('manusPrice')}" (${EXPR.ratio}). We count cost as ${FORMULA.cost}, which is our arithmetic on their price ratio. The toy ignores three things in a real provider's cache: it expires (lesson 5.23), it has minimum lengths, and on Anthropic's API writing a cache entry costs more than a fresh token (see the prompt-caching docs in Sources). Hit prices also differ by model, so treat the ratio as a round figure from one post.</p>`,
    ],
    callout: { kind: 'insight', text: 'A long history is paid for again on every call, except the part a cache can reuse.' },
    changes: [['+', `${times(s.reread)} more sent than fresh`]], metrics: chips('every call', `${times(s.reread)} sent per fresh`, 'a cache helps'),
    scene: () => tableCard('Append only, our toy', [['item', 14, 'start'], ['tokens', 406, 'end']], [
      ['calls made', String(s.a.turns)],
      ['tokens sent', n0(s.a.sent)],
      ['of them fresh', n0(s.a.fresh)],
      ['sent per fresh', times(s.reread)],
    ], 'mostly repeats', 3),
  },
  {
    short: 'The window', chapter: 'concept', title: 'The window, and the memory behind it',
    body: [
      `<p>The context has a hard cap, the model's window. Qwen3-8B's config says ${raw(say('qwenCtx'))}. In our toy, append only has no room for the next call after ${s.a.turns} calls of ${TOY.turns}: the history would pass ${fmtInt(LIMIT)} tokens, so the run stops. Our reading: a bigger window moves this cap, but not the quality limit in the next step.</p>`,
      `<p>The window also costs GPU memory. While a chat is alive, the server keeps each token's keys and values (the KV cache, lesson 5.7). For Qwen3-8B in BF16: ${EXPR.kvToken}. A full window of ${fmtInt(LIMIT)} tokens holds ${fmtGB(s.kvMax)} for one chat; our toy's append-only peak holds ${fmtGB(s.a.kv)}. This is our arithmetic from the config, for one chat, on top of the weights.</p>`,
      `<p>So a shorter context saves compute (fewer tokens to read) and memory (a smaller cache to keep warm between turns). The levers below all aim at that.</p>`,
    ],
    callout: { kind: 'tip', text: 'Memory per chat grows linearly with context length: tokens times bytes per token.' },
    changes: [['+', `${fmtGB(s.kvMax)} of KV cache for a full window`]], metrics: chips('GPU memory', `${fmtGB(s.kvMax)} per full chat`, 'fewer chats fit'),
    scene: () => barsCard('KV cache at the peak, one chat', STRATEGIES.map((st, i) => ({ label: st.label, v: s.runs[st.key].kv, text: fmtGB(s.runs[st.key].kv), color: [COL.changed, COL.mixed, COL.hit][i] })), 'shorter is smaller'),
  },
  {
    short: 'Quality', chapter: 'concept', title: 'A longer context is not a better one',
    body: [
      `<p>Even when everything fits, models do not use all of it equally well. Liu et al. moved the passage that answers a question around inside a long input (multi-document question answering, with the language models of that paper's time). They found: "${say('lost')}"</p>`,
      `<p>Chroma's report tested ${SRC_NUMS.chromaModels} models on simple tasks; in its words, "${say('chromaScope')}". It found "${say('chromaUneven')}". Anthropic's engineering post calls the effect <b>context rot</b> and draws the practical conclusion: "${say('finite')}"</p>`,
      `<p>Two limits on this evidence. These studies use plain retrieval or question-answering tasks, not agent runs, and the models are not Qwen3-8B. Our reading: the effect is real enough to plan for, but we cannot say how big it is for your agent. Measure on your own task.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fitting in the window does not mean the model uses it well.' },
    changes: [['~', 'size and quality are separate limits']], metrics: chips('the model', 'quality, not tokens', 'less is often better'),
    scene: () => textCard('Two limits', [
      'the window: what fits at all',
      'attention: what is used well',
      'middle of a long input: weakest',
      'more tokens can mean worse answers',
    ], 'fit is not use'),
  },
  {
    short: 'Stable start', chapter: 'concept', title: 'First lever: keep the start of the prompt fixed',
    body: [
      `<p>Manus argues: "${say('manusCache')}." The cache reuses only a prefix that is identical, so its rules are about not touching the front of the context. Their list: "${say('stable')}" ("${say('timestamp')}"); "${say('appendOnly')}"; and on serialization, "${say('jsonOrder')}" They add: "${say('tools')}", because tool definitions sit near the front.</p>`,
      `<p>In our toy, append only never edits earlier text: ${s.a.breaks} cache breaks (a cache break is a call where earlier text changed, so the cache cannot reuse what follows the change) in ${s.a.turns} calls. If the first line changed on every call, nothing could be reused, and the same run would cost ${fmtInt(s.a.sent)} units instead of ${fmtInt(Math.round(s.a.cost))}: ${times(s.cacheGain)} more (${FORMULA.cost}; our arithmetic on the vendor's price ratio).</p>`,
      `<p>This lever removes no content from the context. It is the first one to check, and it is a rule on how you build the prompt, not a feature to switch on.</p>`,
    ],
    callout: { kind: 'tip', text: 'Static things first, new things last, and never edit what is already sent.' },
    changes: [['+', 'stable prefix, append-only history']], metrics: chips('prompt builder', 'nothing', `${times(s.cacheGain)} cheaper here`),
    scene: () => textCard('Keep the cache working', [
      'system prompt and tools: fixed',
      'no timestamps up front',
      'same key order every time',
      'add new turns at the end only',
    ], 'append, never edit'),
  },
  {
    short: 'Clear results', chapter: 'concept', title: 'Second lever: clear old tool results',
    body: [
      `<p>Once the agent has used a tool result, it rarely needs the raw text again. Anthropic's docs: "${say('clearWhat')}" Their post: "${say('toolClearing')}"</p>`,
      `<p>The Claude platform's beta feature (${raw(CMD.clearType)}, beta header ${raw(CMD.beta)}) clears old results once the prompt passes a trigger. The docs' defaults are a trigger of ${fmtInt(SRC_NUMS.docTrigger)} tokens, keeping the last ${SRC_NUMS.docKeep} tool uses; the example in the docs uses ${raw(CMD.trigger)}, ${raw(CMD.keep)} and ${raw(CMD.clearAtLeast)}. We reuse the example values in the toy: results older than the last ${TOY.keep} shrink to a marker of ${tok(TOY.stub)}, and nothing happens if that would free less than ${tok(TOY.clearAtLeast)}. This is our reading of the docs, not the API itself.</p>`,
      `<p>The catch is the cache. The docs: "${say('invalidates')}" and "${say('clearAtLeastWhy')}" The edit changes text in the middle, so everything after it is read fresh once. In our toy: ${s.c.edits} clearings, ${s.c.breaks} cache breaks, peak context ${fmtInt(s.c.peak)} tokens, and the loop finishes all ${s.c.turns} calls where append only stopped at ${s.a.turns}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Clearing saves tokens but breaks the cache from the first edited result on. Clear in big batches.' },
    changes: [['-', 'old results become short markers'], ['~', 'cache breaks at each clearing']], metrics: chips('the prompt builder', `${s.c.breaks} cache breaks`, `${s.c.turns} calls done`),
    scene: () => tableCard('Clearing rule used in the toy', [['setting', 14, 'start'], ['value', 406, 'end']], [
      ['trigger', `${fmtInt(TOY.trigger)} tokens`],
      ['keep', `last ${TOY.keep} results`],
      ['at least', `${fmtInt(TOY.clearAtLeast)} tokens freed`],
      ['marker left', `${TOY.stub} tokens`],
    ], 'clear in batches', 0),
  },
  {
    short: 'Compaction', chapter: 'concept', title: 'Third lever: summarize the history (compaction)',
    body: [
      `<p>Anthropic: "${say('compaction')}" The model writes the summary. Our reading: the new history differs from the old one right after the system prompt and the task, so the cache restarts there.</p>`,
      `<p>In our toy a summary of ${tok(TOY.summary)} (assumed) replaces the history whenever the context passes ${tok(TOY.trigger)}. That happened ${s.k.edits} times, with ${s.k.breaks} cache breaks. The context peaks at ${fmtInt(s.k.peak)} tokens, and the loop finishes all ${s.k.turns} calls. The toy does not count the extra calls that write the summaries, so its cost is too low by that amount.</p>`,
      `<p>The risk is what the summary leaves out. Anthropic: "${say('tooAggressive')}" Clearing results drops only tool output and keeps the agent's own calls and text. Compaction drops everything that the summary does not repeat. The toy counts tokens only, so it cannot show this loss.</p>`,
    ],
    callout: { kind: 'warn', text: 'A summary is lossy. Test it by asking the agent about earlier decisions.' },
    changes: [['~', 'history replaced by a summary'], ['-', 'detail the summary skips']], metrics: chips('the model writes it', `${s.k.breaks} cache breaks`, `${s.k.turns} calls done`),
    scene: () => barsCard('Calls finished, our toy', STRATEGIES.map((st, i) => ({ label: st.label, v: s.runs[st.key].turns, text: `${s.runs[st.key].turns} of ${TOY.turns}`, color: [COL.changed, COL.mixed, COL.hit][i] })), 'only append stops'),
  },
  {
    short: 'Outside it', chapter: 'concept', title: 'Fourth lever: keep it outside the window',
    body: [
      `<p>Some content never needs to enter the context. <b>Notes</b>: Anthropic describes notes this way: "${say('notes')}", and they are read back later, for example from a ${raw(CMD.notes)} file. <b>References</b>: agents "${say('jit')}" and load data only when needed. Manus calls its compression restorable: "${say('restorable')}." A page's text can go as long as its address stays.</p>`,
      `<p><b>Sub-agents</b>: a second agent searches in its own clean context and returns a summary. Anthropic says a sub-agent may explore "${say('subExplore')}" and then "${say('subagent')}". So the main context takes in only the short summary, and the details stay in the sub-agent's window. MemGPT, an earlier paper, proposed a related system for moving information in and out of the context: "${say('memgpt')}"</p>`,
      `<p>The price is time and care. Anthropic: "${say('tradeoff')}", and the agent must know what to store and when to look. Our reading: this lever needs the most design work, since the agent and its tools must decide what to store and where.</p>`,
    ],
    callout: { kind: 'insight', text: 'Keep a pointer in the context and the content outside it.' },
    changes: [['+', 'notes, files and sub-agents']], metrics: chips('files and sub-agents', 'extra calls and care', 'longer tasks'),
    scene: () => textCard('Outside the window', [
      'notes the agent writes and re-reads',
      'paths and links instead of contents',
      'sub-agents return short summaries',
      'slower, and needs good tools',
    ], 'point, do not paste'),
  },
  {
    short: 'The goal', chapter: 'concept', title: 'Keeping the goal and the errors in view',
    body: [
      `<p>Three practices from Manus, reported from production, not tested in the post. First, recitation: the agent keeps a ${raw(CMD.todo)} file and rewrites it as it works. Their reading: "${say('recite')}" which keeps the goal near the end, where the position study above found models read well, at the start or the end of the input.</p>`,
      `<p>Second, keep the failures. Manus: "${say('wrongStuff')}", because the model then sees that an action failed and is less likely to repeat it. This pulls against clearing: clear the bulky successful results first, and think before dropping an error.</p>`,
      `<p>Third, watch for patterns the model copies. Manus: "${say('rut')}" A context full of near-identical steps invites one more identical step. These three are advice from one team's experience. Our reading: treat them as things to try and test, not as laws.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put the goal where the model reads best: near the end, and say it again as you go.' },
    changes: [['+', 'plan rewritten near the end'], ['+', 'errors kept in view']], metrics: chips('the end of the context', 'a few tokens per turn', 'goal not forgotten'),
    scene: () => textCard('Goal and errors', [
      'rewrite the plan every few steps',
      'leave failed attempts visible',
      'vary the format of repeated steps',
      'test each on your own task',
    ], 'goal near the end'),
  },
  {
    short: 'Side by side', chapter: 'concept', title: 'The three runs of the toy side by side',
    body: [
      `<p>Same toy, same random sizes, three ways to treat the history. Cost is ${FORMULA.cost} per call, from the vendor's price ratio of ${CACHED_RATIO}. All sizes are assumptions; this shows how the levers interact, not how much they save in your system.</p>`,
      `<p>${name('append').name}: ${s.a.turns} calls, then out of room; cost ${n0(s.perTurnCost.append)} per call, the lowest, only because its calls were all early and small. ${name('clear').name}: ${s.c.turns} calls, ${s.c.breaks} cache breaks, ${n0(s.perTurnCost.clear)} per call, with a context that stays large (${n0(s.avg.clear)} tokens on average). ${name('compact').name}: ${s.k.turns} calls, ${s.k.breaks} cache breaks, ${n0(s.perTurnCost.compact)} per call, average context ${n0(s.avg.compact)} tokens, and no count for the summarizing calls.</p>`,
      `<p>Our reading: in this toy, of the two levers that finish all the calls, compaction leaves the smaller context and breaks the cache less often, but it is the only lever that can lose what the agent will need, and the toy cannot show that. Clearing is gentler but leaves a larger context. The toy measures cost and room, not answer quality, and we ran no model.</p>`,
    ],
    callout: { kind: 'insight', text: 'Every lever trades cost against what the agent can still see. The toy shows the cost side only.' },
    changes: [['~', 'cost per call and room to continue']], metrics: chips('toy loop', `${n0(s.perTurnCost.compact)} per call`, `${s.k.turns} calls done`),
    scene: () => tableCard('Three runs, our toy', [['run', 14, 'start'], ['calls', 210, 'end'], ['peak', 310, 'end'], ['cost/call', 406, 'end']],
      STRATEGIES.map((st) => [st.label, String(s.runs[st.key].turns), n0(s.runs[st.key].peak), n0(s.runs[st.key].cost / s.runs[st.key].turns)]), 'cost against room', 2),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to do first',
    body: [
      `<p>Our reading, in the order that costs least and risks least. One: return less from each tool at the source, so the tokens never enter. Two: keep the front of the prompt fixed so the cache works. Three: clear old tool results in large batches. Four: move bulky or long-lived information to files and notes, and use sub-agents for noisy searches. Five: summarize last, because it can lose what you will need.</p>`,
      `<p>Anthropic's post closes with short advice: ${say('simplest')}. It describes the aim of context engineering as "${say('smallest')}."</p>`,
      `<p>What we did not check: no GPU run and no model run, so the toy has no quality numbers, and the sources are engineering posts and docs from one lab and one product team, one vendor report and two papers, none run on this toy's setup. Next: when to send a request to a cheap model first (lesson 10.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'Shrink what enters, keep the start stable, clear, move outside, and summarize last.' },
    changes: [['+', 'five levers in order']], metrics: chips('your agent', 'a few design rules', 'a smaller context'),
    scene: () => textCard('Order to try', [
      'smaller tool results',
      'a stable prompt start',
      'clear old results in batches',
      'notes, files, sub-agents',
      'summarize last',
    ], 'least risk first'),
  },
];

export const lesson = {
  id: 't10-context-engineering', number: '10.10', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Context engineering',
  summary: 'What a growing agent context costs in tokens, cache and memory, why a longer context is not a better one, and four ways to keep it small and useful, tried on a seeded toy loop.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.11 Cheap model first', nextHref: '#/10.11/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why each call re-sends the whole history', step: 3 },
    { text: 'Why a longer context is not a better one', step: 5 },
    { text: 'Clearing, summaries and notes, and what each breaks', step: 7 },
    { text: 'Compare three runs of one toy loop', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-context-engineering.py', import.meta.url), 'The toy agent loop under three ways of handling a growing context: append only, clear old tool results, and compaction. Change the sizes, the trigger or the number of results kept and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-context-engineering/math.js'),
  },
};
