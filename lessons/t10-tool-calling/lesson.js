// Lesson 10.9: tool calling. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-tool-calling.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, MODEL, VLLM, TOK, TOOLS, USER, CALL, TFORMER, GORILLA, GTAB, P_CALL, N_CALLS,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1, jd,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const f2 = (x) => x.toFixed(2);
const callText = `<tool_call>\n${jd(CALL)}\n</tool_call>`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A chat model can only write text',
    body: [
      `<p>An assistant that checks the weather or looks up an order has to run code. But a language model has no way to do that. The Hugging Face Agents course says it directly: "${say('textOnly')} ${say('noCall')}"</p>`,
      `<p>So <b>tool calling</b> is an agreement about text. Your app tells the model which functions exist. The model answers with a message that <i>asks</i> for one, in a fixed format. Your code (or the server in front of the model) reads that message, runs the function, and puts the result back into the chat. The transformers docs: "${say('handle')}"</p>`,
      `<p>This lesson follows one question, "${esc(USER)}", through ${MODEL}: what its prompt looks like, what it writes back, what the server does with that text, how models learn the format, and the ways a call can go wrong. We ran no model. The prompts are our re-implementation of the template, and the failing outputs at the end are written by us.</p>`,
    ],
    callout: { kind: 'insight', text: 'The model never runs anything. It writes text that asks for a call, and your code does the rest.' },
    changes: [['+', 'a call is text the model writes']], metrics: chips('app, server, model', 'tool text per prompt', 'call as plain text'),
    scene: () => textCard('One tool call, in moves', [
      'the app sends the chat and a tool list',
      'the model writes text that asks for a call',
      'the app runs the function',
      'the result goes back, the model answers',
    ], 'text in, text out'),
  },
  {
    short: 'Tools in the prompt', chapter: 'concept', title: 'A tool is a description inside the prompt',
    body: [
      `<p>The model learns that a tool exists the same way it learns anything at run time: from its prompt. The Agents course: "${say('sysPrompt')}."</p>`,
      `<p>The description has to be exact about two things: what the tool does and what inputs it takes. The transformers library uses a <b>JSON schema</b> for this: a small JSON description of a value, with its keys, their types and which keys are required. The transformers docs build one for you from a Python function: "${say('autoSchema')}" They also say what counts: "${say('signature')}"</p>`,
      `<p>Our running example has two tools, taken from those docs: <code>${esc(TOOLS[0].function.name)}</code> (needs a location and a unit) and <code>${esc(TOOLS[1].function.name)}</code> (needs a location). Their descriptions are plain sentences such as "${say('docTemp1')}"; the argument notes are sentences too.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the tool name, its description and each argument note as if a new colleague had only that to go on. The model has only that.' },
    changes: [['+', 'name, types and purpose per tool']], metrics: chips('system turn', 'text for every tool', 'a schema per tool'),
    scene: () => tableCard('Two tools, as the model sees them', [['tool', 14, 'start'], ['needs', 406, 'end']], [
      [TOOLS[0].function.name, 'location, unit'],
      [TOOLS[1].function.name, 'location'],
    ], 'name, types, purpose', 0),
  },
  {
    short: 'The template', chapter: 'concept', title: `What ${MODEL}'s chat template writes`,
    body: [
      `<p>A <b>chat template</b> is a small program shipped with the model. It turns the list of messages into the one string the model reads (lesson 8.2). The template is ${MODEL}'s own file, the string inside its <code>tokenizer_config.json</code>. With tools, it writes a system turn that says: ${code('toolsIntro')} then one JSON line per tool, then: ${code('callIntro')}</p>`,
      `<p>We re-implemented the tool branches of that template (the pieces are checked word for word against the saved file) and rendered our chat. The tools add ${fmtInt(s.len.tools)} characters to a ${fmtInt(s.len.none)}-character prompt: ${fmtInt(s.len.firstTool)} for the first tool and ${fmtInt(s.len.secondTool)} for the second. That is characters, not tokens: we saved no tokenizer, so we did not count tokens. And this is our rendering; we did not run the real renderer to compare byte for byte.</p>`,
      `<p>The model's own call comes back in this shape: ${raw(callText)} The two tags are added tokens in the tokenizer config, ids ${TOK.call} and ${TOK.callEnd}, so each tag is one token (our reading of the config).</p>`,
    ],
    callout: { kind: 'insight', text: 'Every tool you list is text the model reads on every request, so a long tool list is a long prompt.' },
    changes: [['+', `tools add ${fmtInt(s.len.tools)} characters`]], metrics: chips('system turn', `${fmtInt(s.len.tools)} characters`, 'a fixed call format'),
    scene: () => tableCard('The system turn we rendered', [['part', 14, 'start'], ['characters', 406, 'end']], [
      ['without tools', fmtInt(s.len.none)],
      ['first tool adds', fmtInt(s.len.firstTool)],
      ['second tool adds', fmtInt(s.len.secondTool)],
      ['with both tools', fmtInt(s.len.r1)],
    ], 'tools are prompt text', 3),
  },
  {
    short: 'Round trip', chapter: 'concept', title: 'One round trip, as the model sees it',
    body: [
      `<p>The first request holds the system turn, the tools and the question. The model answers with the call text. Your code runs the function and appends two messages: the assistant's call, and a message with the <code>tool</code> role holding the result. The transformers docs add: "${say('alwaysString')}"</p>`,
      `<p>In ${MODEL}'s template, the result is not written as a separate kind of turn. The template's tool branch opens a user turn (${raw('<|im_start|>user')}) and wraps the result in response tags. The second request is then the whole first one, plus the call, plus the result. In our rendering that is ${fmtInt(s.len.r2)} characters, and the first request is the first ${pct(s.prefix.share, 1)} of it. In the docs' example, the model then replies: "${say('answerMsg')}"</p>`,
      `<p>Because the second prompt starts with the whole first prompt (our check on our rendering, with thinking left on), an engine with prefix caching (lesson 5.23) can reuse the work already done on the tools block. That only holds while the tools stay first and unchanged between requests.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the tool list identical and in the same place on every request, so the start of the prompt can be reused.' },
    changes: [['+', 'result returns as a user turn'], ['~', 'second prompt contains the first']], metrics: chips('two requests', `${fmtInt(s.len.r2)} characters`, 'first is a prefix'),
    scene: () => tableCard('Two prompts, one chat', [['prompt', 14, 'start'], ['characters', 406, 'end']], [
      ['first, the question', fmtInt(s.len.r1)],
      ['second, with the result', fmtInt(s.len.r2)],
      ['first as part of second', pct(s.prefix.share, 1)],
    ], 'the chat is re-sent', 1),
  },
  {
    short: 'Parser', chapter: 'concept', title: 'The server turns text back into a call',
    body: [
      `<p>The reply is a string. A <b>tool parser</b> in the server finds the call in it and builds the <code>tool_calls</code> field your code reads. vLLM ${VLLM} has parsers for many model families; the one for the format above is the Hermes parser (Qwen's doc: "${say('qwenTemplate')}"). It searches the text with this pattern: ${code('regex')} That is: a call between the two tags, or a start tag followed by everything to the end (so a missing closing tag is tolerated). Each match goes through a JSON reader. The arguments are kept as JSON text, as its code comment says: "${say('argsString')}"</p>`,
      `<p>If anything in that step fails, the parser logs ${code('hermesLog')} and then returns ${code('hermesBack')}. In words: no call, and the whole raw text as ordinary content. Your code gets a normal-looking reply with the call tags still in it. Our reading of the parser file: it does not check the tool name or the arguments against your schema either; that is left to you.</p>`,
      `<p>To start the server, Qwen's function-calling doc gives: ${code('qwenServe')}. It is written for an earlier vLLM. The vLLM ${VLLM} docs we saved name the Hermes parser for Qwen2.5 and QwQ and do not list ${MODEL}; we did not run this pair, so we cannot say it works.</p>`,
    ],
    callout: { kind: 'warn', text: 'A broken call does not raise an error. It arrives as plain text, so your code must look for call tags in replies that have no tool calls.' },
    changes: [['+', 'regex, then a JSON reader'], ['~', 'any failure returns plain text']], metrics: chips('server, after model', 'one parser per family', 'tool_calls or text'),
    scene: () => textCard('From text to a tool call', [
      'find call tags with a pattern',
      'read the JSON between them',
      'any error: no call, text returned',
      'otherwise: a name and arguments',
    ], 'a parser, not the model'),
  },
  {
    short: 'Toolformer', chapter: 'concept', title: 'One way to learn calls: keep what helps',
    body: [
      `<p>How does a model come to write a call at the right moment? One published answer is Toolformer (Schick et al., ${TFORMER.year}; a ${TFORMER.billions}B GPT-J model). Its idea in the paper's words: "${say('tfIdea')} ${say('tfSelf')} ${say('tfFinetune')}" <b>Self-supervised</b> here means no human marks which calls are good; the text itself is the judge.</p>`,
      `<p>The judge is the loss: how surprised the model is by the next real words of the text (lesson 0.6). A call is kept when "${say('tfHelpful')}" Their default settings (they used looser ones for the calculator and translation tools): they only try calls at positions where the chance of starting a call is at least ${pct(TFORMER.sample)}, keep the top ${TFORMER.positions} positions and sample up to ${TFORMER.calls} calls for each, and "${say('tfKeep')}" Then the model is fine-tuned on the text with the kept calls written in.</p>`,
      `<p>This is one recipe, from a ${TFORMER.billions}B model and a handful of simple tools such as a calculator. We saved no source that says how ${MODEL} was trained for tool use, so we make no claim about it. What this shows is that "when to call" can be learned from text alone, without anyone labelling it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Toolformer keeps a call only if its result makes the next real words easier to predict.' },
    changes: [['+', 'keep calls that lower the loss']], metrics: chips('data, then fine-tune', `keep at ${f1(TFORMER.keep)} loss drop`, 'calls it chose itself'),
    scene: () => textCard('Toolformer builds its own data', [
      'sample calls inside ordinary text',
      'run them and read the results',
      'keep a call if the next words get easier',
      'fine-tune on the kept calls',
    ], 'the loss is the judge'),
  },
  {
    short: 'Gorilla', chapter: 'concept', title: 'Another way: fine-tune on real API documents',
    body: [
      `<p>Gorilla (Patil et al., ${GORILLA.year}) took the other road: write instructions and the correct call for real APIs, then fine-tune. "${say('gFine')}" Its first two API sets: "${say('gSize')}". The third set, Hugging Face models, has ${GORILLA.hf} entries (the most downloaded models per task, as the paper describes it).</p>`,
      `<p>It also defined what "made up" means: "${say('gHallu')}". And "${say('gError')}" So an invented tool and a wrongly used real tool are counted separately. Calls were compared by their syntax tree against the reference call (${code('gAst')}), because the same job has many correct calls.</p>`,
      `<p>The numbers, with the setup beside them: Torch Hub, zero-shot (no retrieved documents), judged by that tree match, models of ${GORILLA.year}. For GPT-4 the authors write "${say('gBase')}". GPT-4 got ${f1(GTAB.gpt4.right)}% right and invented a tool in ${f1(GTAB.gpt4.invented)}% of cases. Gorilla got ${f1(GTAB.gorilla.right)}% right and invented a tool in ${f1(GTAB.gorilla.invented)}%. Its wrong-API errors were higher (${f1(GTAB.gorilla.wrongApi)}% against ${f1(GTAB.gpt4.wrongApi)}%). Our reading: training on the exact APIs removed most invented tools. That is a result about those APIs and those models, not a rule for every model.</p>`,
    ],
    callout: { kind: 'warn', text: 'A made-up tool and a real tool used wrongly are different failures. Count them separately.' },
    changes: [['+', 'fine-tune on documented calls']], metrics: chips('Torch Hub, zero-shot', `${f1(GTAB.gpt4.invented)}% vs ${f1(GTAB.gorilla.invented)}%`, 'fewer invented tools'),
    scene: () => barsCard('Torch Hub, zero-shot (Gorilla paper)', [
      { label: 'GPT-4 right', v: GTAB.gpt4.right, text: `${f1(GTAB.gpt4.right)}%`, color: COL.hit },
      { label: 'GPT-4 invented', v: GTAB.gpt4.invented, text: `${f1(GTAB.gpt4.invented)}%`, color: COL.changed },
      { label: 'Gorilla right', v: GTAB.gorilla.right, text: `${f1(GTAB.gorilla.right)}%`, color: COL.hit },
      { label: 'Gorilla invented', v: GTAB.gorilla.invented, text: `${f1(GTAB.gorilla.invented)}%`, color: COL.changed },
    ], 'invented tools fell'),
  },
  {
    short: 'Forcing', chapter: 'concept', title: 'Forcing the format with tool_choice',
    body: [
      `<p>The server can force a call, using the grammar masks of lesson 5.29. With a named tool or with <code>required</code>, vLLM uses them: "${say('named')}" The call is well formed, not a good call. The first use of a schema also costs time: "${say('firstUse')}"</p>`,
      `<p>With <code>auto</code> there is no grammar by default: "${say('autoLeak')}" The server can raise that floor with ${raw(CMD.strictFlag)}, which constrains the call markup and the function name for every request that carries tools. The docs' table for what each setting asks of the model: named, "${say('oblNamed')}"; required, "${say('oblReq')}"; auto, "${say('oblAuto')}"; none, "${say('oblNone')}".</p>`,
      `<p>Our reading: a grammar fixes the shape of a call, never its meaning, so the wrong-place call in our demo would pass. And a reply cut by the token limit can still be cut, as in lesson 5.29. One more warning, from the same docs: "${say('llamaSmall')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'For a service that must always get a call, set required or a named tool. For auto, add the server-side strict level.' },
    changes: [['+', 'grammar-forced calls'], ['~', 'auto has no grammar by default']], metrics: chips('server setting', 'seconds, new schema', 'shape, not sense'),
    scene: () => tableCard('What tool_choice asks of the model', [['setting', 14, 'start'], ['the model must', 406, 'end']], [
      ['named', 'call that tool'],
      ['required', 'call at least one'],
      ['auto', 'nothing; calls are optional'],
      ['none', 'not call'],
    ], 'only a grammar forces', 1),
  },
  {
    short: 'How calls fail', chapter: 'concept', title: `${s.total} outputs, and what catches each`,
    body: [
      `<p>The demo below (the Python cell runs it) sends ${s.total} model outputs through two checks: the Hermes-style parser, then our own check of the tool name and the arguments against the schema. We wrote the ${s.total} outputs by hand to show each kind of failure. They say nothing about how often each happens for ${MODEL}; we have no measured rate.</p>`,
      `<p><b>Plain text, no call</b> (${s.cat.text} outputs): a trailing comma, single quotes and an output cut by <code>max_tokens</code> all break the JSON, and the model that only describes the call writes no tag at all. The parser returns the text. <b>Unknown tool</b> (${s.cat.unknown}): the call names a function you never listed, the made-up tool of the Gorilla paper. <b>Bad arguments</b> (${s.cat.args}): a missing required key, a value outside the allowed list, and arguments sent as a JSON string rather than an object. The transformers docs warn about that last one: "${say('stringWarn')}"</p>`,
      `<p>Three outputs are fine though they look odd: text before the call, two calls at once (the docs note "${say('oneCall')}"), and a missing closing tag, which the parser's second branch accepts. The last output has the right shape and the wrong place: Paris, Texas for Paris, France. Our check accepts it. In all, the check flags ${s.caught} of ${s.total} and accepts ${s.accepted}, but only ${s.right} are right.</p>`,
    ],
    callout: { kind: 'warn', text: 'A call that parses and fits the schema can still ask for the wrong thing. Only a test with a known answer finds that.' },
    changes: [['+', 'flag unknown tools and bad arguments'], ['~', 'a schema check cannot see wrong values']], metrics: chips('parser, then our check', `${s.accepted} accepted, ${s.right} right`, `${s.caught} of ${s.total} flagged`),
    scene: () => barsCard(`${s.total} hand-written outputs`, [
      { label: 'parsed, right', v: s.right, text: String(s.right), color: COL.hit },
      { label: 'parsed, wrong', v: s.accepted - s.right, text: String(s.accepted - s.right), color: COL.mixed },
      { label: 'plain text', v: s.cat.text, text: String(s.cat.text), color: COL.changed },
      { label: 'unknown tool', v: s.cat.unknown, text: String(s.cat.unknown), color: COL.changed },
      { label: 'bad arguments', v: s.cat.args, text: String(s.cat.args), color: COL.changed },
    ], 'parsed is not right'),
  },
  {
    short: 'Compounding', chapter: 'concept', title: 'Small failure rates add up over a task',
    body: [
      `<p>A task with many calls in a row needs every call to work. If calls fail independently, the task's chance of success is ${FORMULA.compound}. This is our arithmetic, and the chances in the table are ours to try, not measured for ${MODEL}. Real failures are often not independent: one confusing tool description can break every call to that tool.</p>`,
      `<p>Read the table across a row. At a chance of ${f2(P_CALL[1])} per call, a task of ${N_CALLS[3]} calls goes through ${pct(s.comp[1].byN[3].v)} of the time. At ${f2(P_CALL[0])} it is ${pct(s.comp[0].byN[3].v)}. So the per-call rate you can accept depends on the longest task you run (lesson 10.8 counts what such a loop costs).</p>`,
      `<p>Our reading of what helps. A failure your code can flag, such as an unknown tool or a missing argument, can go back to the model as the tool result with a short error, so it can try again. A failure your code cannot flag cannot be retried that way. Measuring whole tasks, not single calls, is the subject of lesson 10.9a.</p>`,
    ],
    callout: { kind: 'insight', text: 'Per-call success rates multiply. Long tasks need a per-call rate much higher than it looks.' },
    changes: [['+', 'multiply the chances across calls']], metrics: chips('a task, many calls', `${pct(s.comp[1].byN[3].v)} at ${f2(P_CALL[1])} each`, 'rates multiply'),
    scene: () => tableCard('A task goes through (our arithmetic)', [['calls', 14, 'start'], ...P_CALL.map((p, i) => [`p ${f2(p)}`, [200, 305, 406][i], 'end'])], N_CALLS.map((n, j) => [String(n), ...s.comp.map((c) => pct(c.byN[j].v))]), `${pct(s.comp[1].byN[3].v)} after ${N_CALLS[3]} calls`, 3),
  },
  {
    short: 'Thinking', chapter: 'concept', title: 'Thinking models and tool calls',
    body: [
      `<p>${MODEL} thinks before it answers: "${say('qwenThink')}" The template has a switch for it, <code>enable_thinking</code>; when it is false, the template writes an empty thinking block at the start of the reply, so the model has nothing to think about first.</p>`,
      `<p>Thinking changes how a call can be found. Qwen's doc: a template based on stop words, such as ReAct, is not recommended for reasoning models, "${say('qwenStop')}". Our reading: the tag format above avoids that, because the parser looks for call tags, not for a stop word. The tags could still appear inside the thinking text, though, and we found no source that says how the parser treats that, so test it.</p>`,
      `<p>The template also decides which earlier thinking to show again. It finds the last real user question (a variable called ${raw('last_query_index')}) and, our reading, keeps the thinking of assistant turns after it, which are the steps of the current tool loop, and drops the thinking of earlier questions. We did not run it to confirm. On the server side, vLLM turns off special-token skipping for tool requests (${raw(say('skipSpecial'))}). Its code comment gives the reason: the call tokens are marked special in some models, and a skipped token never reaches the parser. In ${MODEL}'s config the call tags are marked not special (their entries say ${raw('"special": false')}), so this changes nothing here (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the call format and parser that the model authors name, and read the raw text between calls when you debug a thinking model.' },
    changes: [['~', 'thinking sits beside the calls']], metrics: chips('template and parser', 'thinking in prompt', 'tags found by parser'),
    scene: () => textCard('A thinking model in a tool loop', [
      'the model may think before a call',
      'the parser looks for call tags',
      'stop-word formats can fire in thinking',
      'the template can switch thinking off',
    ], 'thinking sits beside calls'),
  },
  {
    short: 'MCP and design', chapter: 'concept', title: 'MCP, and how to design a tool the model can use',
    body: [
      `<p>So far the tools lived inside one app. <b>MCP</b>, the Model Context Protocol, is a standard way to put a tool in another program and let many apps use it. The spec we saved says: "${say('mcpArch')}" It "${say('mcpJson')}". A <b>host</b> is the app the user runs; a <b>client</b> is the part of it that holds one connection; a <b>server</b> is the program that offers the tools.</p>`,
      `<p>The client asks for the tools: "${say('mcpList')}" Each tool has a name, a description and a schema in the field "${say('mcpSchema')}". That is the same kind of description as in the second step, so it ends up in the prompt in the same way. Our reading: MCP changes who supplies the tool list and who runs the call. It does not change what the model sees or writes. We did not run an MCP server.</p>`,
      `<p>The spec says who decides: "${say('mcpModel')}". It also asks for a person to stay in charge: "${say('mcpHuman')}" Errors split in two. A call that ran and failed comes back in the result. The spec: "${say('mcpErr')}" That matches the idea in the compounding step of sending a short error back as the tool result.</p>`,
      `<p>Now the design. Anthropic's post on building agents has an appendix on tools, written from their coding agents. Its advice for a definition: "${say('aeShoes')}" Also: "${say('aePoka')}" Their example, from an agent built for the SWE-bench coding tests: the model slipped on relative file paths once it had left the root folder, so "${say('aeAbs')}" and it then used the tool without that mistake. That is the authors' report of their own setup, not a measurement we repeated.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write each tool description for a model that has nothing else to go on, and shape the arguments so the wrong call is hard to write.' },
    changes: [['+', 'tools can live in an MCP server'], ['+', 'design tools to be hard to misuse']], metrics: chips('host, client, server', 'a description per tool', 'shared across apps'),
    scene: () => textCard('MCP and tool design', [
      'host: the app the user runs',
      'client: one connection to a server',
      'server: offers the tools and runs them',
      'design: clear text, hard-to-misuse arguments',
    ], 'same prompt text, new plumbing'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Where each failure shows up',
    body: [
      `<p>Four places to look, in the order a call travels. Template: are the tools in the prompt, is the call format the one the parser expects? Parser: did the reply come back as <code>tool_calls</code> or as plain text with tags in it? Check: is the tool known, do the arguments fit the schema? Test: is the call the right call?</p>`,
      `<p>Cost to remember: the tool list is prompt text on every request (${fmtInt(s.len.tools)} characters for two tools in our rendering), and the second request contains the first, so a stable tool list lets a prefix cache help.</p>`,
      `<p>Next: how to keep an agent's context useful as it grows (lesson 10.10).</p>`,
    ],
    callout: { kind: 'tip', text: 'Log the raw text of every reply without a parsed call. That is where silent failures live.' },
    changes: [['+', 'template, parser, check, test']], metrics: chips('four places', 'prompt text per tool', 'failures you can name'),
    scene: () => textCard('Where to look when a call fails', [
      'template: are the tools in the prompt?',
      'parser: call or plain text?',
      'check: known tool, valid arguments?',
      'test: is it the right call?',
    ], 'template, parser, check, test'),
  },
];

export const lesson = {
  id: 't10-tool-calling', number: '10.9', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Tool calling',
  summary: `How a chat model asks for a function call as plain text, how the template and the server's parser carry it, how models were taught the format, and the ways a call can fail, with ${MODEL} and vLLM ${VLLM}.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.10 Context engineering', nextHref: '#/10.10/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How tools reach the model as prompt text', step: 2 },
    { text: 'What the server does with the reply', step: 5 },
    { text: 'How models can learn the call format', step: 6 },
    { text: 'The ways a call fails, and what catches each', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-tool-calling.py', import.meta.url), 'The prompt the chat template writes, the parser and our check on thirteen hand-written outputs, and the chance that a task of several calls goes through. Change a tool, an output or a chance and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-tool-calling/math.js'),
  },
};
