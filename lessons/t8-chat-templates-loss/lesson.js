// Lesson 8.2: chat templates and loss masks. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-chat-templates-loss.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, SPECIAL_IDS, IGNORE, TURN_NAME, CHAT_B, render, esc1,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, times, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, sees, learns) => ({ where: metric(where, 'where it happens'), sees: metric(sees, 'what the model sees'), learns: metric(learns, 'what it learns from') });
const turnRows = s.A.turns.map((t) => [TURN_NAME[t.kind], `${fmtInt(t.trained)} of ${fmtInt(t.n)}`]);

const steps = [
  {
    short: 'The view', chapter: 'problem', title: 'What does the model see, and what does it learn from?',
    body: [
      `<p>You send a chat: a list of messages, each with a role (user, assistant or tool) and some text. The model has no such list. It predicts the next token (lesson 2.6), so the chat must first become one run of tokens. Hugging Face's docs say it plainly: "${say('justTokens')}"</p>`,
      `<p>Two questions follow. What exact tokens does the model see, tool messages included? And when we fine-tune on chats (SFT, supervised fine-tuning: show the model good replies and train it to write them), which tokens does it learn from?</p>`,
      `<p>We follow two small chats through Qwen3-8B's own chat template. Chat A: a question, a tool call, the tool's reply and a final answer. Chat B: one short question and answer. Our tokenizer is a toy (every tag is one token, then words and marks), not Qwen's own (lesson 2.1), so token counts here show the idea, not Qwen's counts. We did not run the real template: we ported the branches these chats use.</p>`,
    ],
    callout: { kind: 'insight', text: 'The model never sees a list of messages. It sees one string, cut into tokens.' },
    changes: [['+', 'one token sequence per chat']], metrics: chips('train and serve', 'one token list', 'to be decided'),
    scene: () => textCard('From chat to loss', [
      'messages: a role and a text each',
      'template: one string with markers',
      'tokenizer: one list of ids',
      'loss: only on tokens we choose',
    ], 'a chat is one string'),
  },
  {
    short: 'Template', chapter: 'concept', title: 'The template writes the markers',
    body: [
      `<p>A <b>chat template</b> is a small program (Jinja, a text-template language) saved with the tokenizer. It prints the messages with marker tokens between them. Different models use different markers: ${qt('formats')}</p>`,
      `<p>Qwen3 opens a turn with ${raw('<|im_start|>')}, the role and a newline, then the text, then ${raw('<|im_end|>')} and a newline. Our port renders chat B as: ${raw(esc1(render(CHAT_B)))}</p>`,
      `<p>Look for what you did not write: an empty thinking block (${raw('<think>')} to ${raw('</think>')}) before the answer. The next steps explain it.</p>`,
    ],
    callout: { kind: 'tip', text: `Print the rendered text of one example before you train. It is the real input.` },
    changes: [['+', 'role markers around every message']], metrics: chips('tokenizer', 'markers and text', 'not yet'),
    scene: () => textCard('Chat B after the template', [
      '<|im_start|>user',
      'Name a colour.<|im_end|>',
      '<|im_start|>assistant',
      '<think> (empty) </think>',
      'Blue.<|im_end|>',
    ], 'markers around every turn'),
  },
  {
    short: 'Special tokens', chapter: 'concept', title: 'Each marker is one token',
    body: [
      `<p>The markers are not spelled out letter by letter. Qwen3-8B's tokenizer file lists each as one entry with its own id: ${Object.entries(SPECIAL_IDS).map(([t, id]) => `${raw(t)} is ${id}`).join(', ')}. The tool-call and thinking tags are in the same list. The file marks the first two as special and the others as not; we did not trace what code reads that flag.</p>`,
      `<p>Because the template already writes these tokens, adding them again is a bug. Transformers' docs warn: "${say('doubleSpecial')}" If you render to text first and tokenize after, pass ${raw(CMD.noSpecial)}.</p>`,
      `<p>Our toy tokenizer gives chat A ${fmtInt(s.A.N)} tokens and chat B ${fmtInt(s.B.N)}. Qwen's real tokenizer would give other counts; the markers would still be one token each.</p>`,
    ],
    callout: { kind: 'warn', text: 'Render with the template, tokenize once, and never add the special tokens a second time.' },
    changes: [['+', 'one id per marker']], metrics: chips('tokenizer', 'one id per marker', 'not yet'),
    scene: () => tableCard('Qwen3-8B marker ids', [['token', 14, 'start'], ['id', 406, 'end']], Object.entries(SPECIAL_IDS).map(([t, id]) => [t, String(id)]), 'one token each'),
  },
  {
    short: 'Serving', chapter: 'concept', title: 'At serving the prompt stops at the header',
    body: [
      `<p>When a model answers, the server renders the chat with ${raw(CMD.apply)}. The last argument adds the start of an assistant turn: ${raw(say('tmplGen'))}. Without it, ${qt('confused')} (Hugging Face's wording), for example by carrying on the user's message.</p>`,
      `<p>The model then writes the reply and ends it with ${raw('<|im_end|>')}. That token is the model's end-of-sequence token: ${code('eos')} in the tokenizer file, so the server stops there (our reading). ${qt('continues')}</p>`,
      `<p>So training text and serving text must match. In training the whole turn is there, header, reply and end token. The model has to be shown the end token as something to write, or it will not know where to stop.</p>`,
    ],
    callout: { kind: 'insight', text: 'Serving gives the model the header and asks it to write the rest, ending with the end token.' },
    changes: [['+', 'header supplied by the server']], metrics: chips('server', 'prompt up to the header', 'writes reply, stops'),
    scene: () => textCard('One assistant turn', [
      'serving: prompt ends at the header',
      'the model writes the reply',
      'the model writes <|im_end|> and stops',
      'training: same text, reply included',
    ], 'prompt stops, reply follows'),
  },
  {
    short: 'Think block', chapter: 'concept', title: 'The template can change what you wrote',
    body: [
      `<p>Qwen3's template does not print every assistant message the same way. Its rule for the thinking block is this line: ${raw(say('tmplThink'))}. It runs only for an assistant message that comes after the final user question, and then only if that message is the last one or has reasoning. The last one gets the block even when the reasoning is empty. Earlier assistant turns are printed without it (our reading of the template). In our chat B that is the empty block before the answer; in chat A only the final answer has one, not the tool call.</p>`,
      `<p>TRL, Hugging Face's training library, calls this out for tool use: it ships its own patched Qwen3 training template. Its docs say the original prints the thinking block only in some positions, ${qt('qwenDiff')}. TRL's rule for any template: ${qt('prefixPres')}</p>`,
      `<p>Our reading: the same assistant message can be rendered differently in training than it will be when it becomes history in a later request, so check the rendered text against what your server sends. With thinking off, the server's header can already hold an empty block: ${raw(say('tmplNoThink'))}</p>`,
    ],
    callout: { kind: 'warn', text: 'A template can add or drop text depending on where a message sits. Read the rendered training text.' },
    changes: [['~', 'rendering depends on position']], metrics: chips('template', 'empty think block', 'check it'),
    scene: () => tableCard('Chat A: think block in the text', [['turn', 14, 'start'], ['block', 406, 'end']], [
      ['tool call', 'none'],
      ['final answer', 'empty block'],
    ], 'depends on position'),
  },
  {
    short: 'Tool messages', chapter: 'concept', title: 'Tool calls and tool results',
    body: [
      `<p>A model cannot run a tool. Transformers' docs: "${say('yourJob')}" The call goes in an assistant message as a <code>tool_calls</code> entry; the result goes in a message with the <code>tool</code> role. ${qt('alwaysString')}</p>`,
      `<p>Qwen3's template prints a call inside the assistant turn between <code>&lt;tool_call&gt;</code> tags as a small JSON object (name and arguments). The result comes back as a <i>user</i> turn: the template opens it with ${raw(say('tmplToolUser'))} and wraps the text in <code>&lt;tool_response&gt;</code> tags. When you pass tools, the template adds a system turn that says: ${qt('tmplTools')} and ${qt('tmplCall')} (Tool calling in more depth: lesson 10.9.)</p>`,
      `<p>So the model wrote the call, but the environment wrote the result. That matters for the loss, two steps on. Chat A (our port): ${raw(esc1(s.A.text))}</p>`,
    ],
    callout: { kind: 'insight', text: 'In the token stream a tool result looks like a user turn. Who wrote it decides if it is trained.' },
    changes: [['+', 'call by the model, result by the environment']], metrics: chips('assistant and tool turns', 'call, then result', 'only the call'),
    scene: () => tableCard('Who wrote each part of chat A', [['part', 14, 'start'], ['author', 406, 'end']], [
      ['user question', 'the user'],
      ['tool call', 'the model'],
      ['tool reply', 'the environment'],
      ['final answer', 'the model'],
    ], 'the result is not the model\'s', 2),
  },
  {
    short: 'The loss', chapter: 'concept', title: 'The loss is one number per predicted token',
    body: [
      `<p>Training shows the model the whole token list and asks it, at every position, to guess the next token. The cross-entropy loss (lesson 0.6) scores each guess. In Transformers' code the labels are moved one place so each position is scored against the following token: "${esc(say('shift'))}".</p>`,
      `<p>A label equal to ${IGNORE} means: skip this position. PyTorch's words: ${qt('ignoreDoc')} With the default mean over the batch, ${say('avgNon')} So a skipped token adds nothing to the loss and sends no push to the weights.</p>`,
      `<p>The loss for one chat is therefore: ${FORMULA.mean}. Everything in this lesson is about deciding which tokens get a label and which get ${IGNORE}.</p>`,
    ],
    callout: { kind: 'tip', text: `A label of ${IGNORE} removes a token from the loss. The token is still read; it is just not scored.` },
    changes: [['+', `label ${IGNORE} = skip`]], metrics: chips('training step', 'every token', 'labelled tokens'),
    scene: () => textCard('Labels for one chat', [
      'each position guesses the next token',
      `label ${IGNORE}: the guess is not scored`,
      'other labels: the guess is scored',
      'loss: the mean of the scored guesses',
    ], 'skipped tokens add nothing'),
  },
  {
    short: 'The mask', chapter: 'concept', title: 'Learn from what the model writes',
    body: [
      `<p>Our rule, close to what TRL's training templates do: train on the tokens the model itself writes at serving time. In chat A that is the tool call and the final answer, each up to and including its ${raw('<|im_end|>')}. Not trained: the user question, the three header tokens that open each assistant turn (in TRL's note on a Gemma template, the header is ${qt('gemmaHeader')}), the newline after each end token, and the tool reply: ${qt('toolEnv')} (TRL's note on a DiffusionGemma template; our reading: the same idea applies here.)</p>`,
      `<p>Chat A has ${fmtInt(s.A.N)} tokens in our toy count. ${fmtInt(s.A.T)} are trained and ${fmtInt(s.A.masked)} are not. Chat B: ${fmtInt(s.B.T)} of ${fmtInt(s.B.N)}. Both include the end token: ${fmtInt(s.A.ends)} end labels in chat A, ${fmtInt(s.B.ends)} in chat B, one per assistant turn.</p>`,
      `<p>One choice is ours: the empty think block of the final turn counts as written by the model, as when thinking is on. With thinking off, the header already holds it, and TRL's patched Qwen3 template keeps that part outside the mask (its wording: "${say('qwenPre')}" stays outside the markers).</p>`,
    ],
    callout: { kind: 'insight', text: 'Train the call and the answer. Skip the user, the headers and the tool reply.' },
    changes: [['+', 'labels only on assistant tokens'], ['-', 'user, header and tool reply']], metrics: chips('label step', 'the same tokens', `${fmtInt(s.A.T)} of ${fmtInt(s.A.N)} trained`),
    scene: () => tableCard('Chat A: trained tokens per turn', [['turn', 14, 'start'], ['trained of total', 406, 'end']], turnRows, `${fmtInt(s.A.T)} of ${fmtInt(s.A.N)} trained`, 1),
  },
  {
    short: 'In TRL', chapter: 'concept', title: 'How TRL builds the mask',
    body: [
      `<p>In TRL you ask for it: ${raw(CMD.assistantOnly)}. The docstring: "${say('asstDoc')}" The trainer renders the chat with ${raw(CMD.retMask)}, which returns a mask of zeros and ones, one per token, and sets every token with a zero to the ignore value: ${raw(say('asstMask'))}. Padding is hidden the same way: ${raw(say('padMask'))}.</p>`,
      `<p>The mask comes from the template itself, which must wrap the assistant text in ${raw(CMD.genKeywords)}. Qwen3's shipped template has no such markers (we looked in the saved file). For known model families such as Qwen3, TRL's docs say ${qt('patches')} when assistant_only_loss is on. If the mask comes out with no ones, this check raises an error: ${raw(say('noAsst'))} So a template with no markers fails loudly.</p>`,
      `<p>For data with a separate prompt and completion there is a second switch, ${raw(CMD.completionOnly)}: ${qt('compDoc')} It needs a prompt-completion dataset and skips the whole prompt, so it is not the same as skipping only the user turns of a long chat.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check one example: decode only the labelled tokens and read what the model is being taught.' },
    changes: [['+', 'assistant_only_loss in the config']], metrics: chips('trainer', 'rendered chat', 'zero or one per token'),
    scene: () => textCard('Labels in TRL', [
      'render the chat with a mask on',
      'mask says no: label set to ignore',
      'template needs generation markers',
      'no assistant tokens: an error',
    ], 'the template decides the mask'),
  },
  {
    short: 'Averaging', chapter: 'concept', title: 'The mean over a batch decides who counts',
    body: [
      `<p>Two ways to average the same labelled tokens. Per example: average inside each chat, then average the chats. Per token: add all losses in the batch and divide by the number of labelled tokens. Transformers does the second when it is given ${raw(CMD.numItems)}: ${raw(say('itemsDiv'))}</p>`,
      `<p>With chat A (${fmtInt(s.A.T)} trained tokens) and chat B (${fmtInt(s.B.T)}) the difference is the weight of one token. Per example a chat-B token counts ${times(s.ratio)} as much as a chat-A token (${EXPR.perExampleW}). Per token they count the same. Our arithmetic.</p>`,
      `<p>The toy losses are random, ${f3(s.lossFloor)} plus a random part below ${f3(s.lossSpan)}, drawn with a seeded generator; they are not measured. Chat A's mean comes out ${f3(s.meanA)}, chat B's ${f3(s.meanB)}, the per-example average ${f3(s.perExample)} and the per-token average ${f3(s.perToken)}. The gap is only the weighting. Batch size and accumulation are the next lesson (8.3).</p>`,
    ],
    callout: { kind: 'warn', text: 'Short answers weigh more under a per-example mean. Know which mean your trainer uses.' },
    changes: [['~', 'per-token mean over the batch']], metrics: chips('loss step', 'labelled tokens', `${times(s.ratio)} weight`),
    scene: () => barsCard('Weight of one trained token', s.weights.map((w) => ({ label: w.label, v: w.v, text: times(w.v), color: w.v > 1 ? COL.changed : COL.hit })), 'who counts more'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Before you train',
    body: [
      `<p>Four checks. Render: print one chat as the template writes it, and compare it with what your server sends. Tokenize once: no second set of special tokens. Label: decode the labelled tokens and see only the assistant's words, tool calls and end tokens. Count: log how many tokens carry a label per batch.</p>`,
      `<p>What we could not show here: a run on real Qwen3 tokens or on a GPU. Our tokenizer is a toy, our template is a port and our losses are made up. The facts that are not ours come from the saved Qwen3-8B tokenizer file, Transformers and TRL docs and code at the versions listed below.</p>`,
      `<p>Next: SFT and its dials, the learning rate, the number of passes and the batch (lesson 8.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Render, tokenize once, decode the labels, count the labelled tokens.' },
    changes: [['+', 'four checks before a run']], metrics: chips('before training', 'rendered text', 'assistant tokens only'),
    scene: () => textCard('Before you train', [
      'render: read the real text',
      'tokenize once',
      'labels: only what the model writes',
      'count labelled tokens per batch',
    ], 'check the labels'),
  },
];

export const lesson = {
  id: 't8-chat-templates-loss', number: '8.2', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Chat templates and loss masks',
  summary: 'How a chat becomes one token sequence in Qwen3-8B\'s template, how tool calls and results appear in it, and which tokens SFT learns from and why.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.3 SFT and its dials', nextHref: '#/8.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'sees', label: 'Sees' }, { key: 'learns', label: 'Learns' }],
  legend: [],
  goals: [
    { text: 'How a chat becomes tokens', step: 2 },
    { text: 'How tool calls and results look', step: 6 },
    { text: 'Which tokens SFT trains on', step: 8 },
    { text: 'How the batch mean weights tokens', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-chat-templates-loss.py', import.meta.url), 'Renders two chats like the Qwen3-8B template, marks which toy tokens the model writes, and compares a per-example mean with a per-token mean. Add a second tool call or change a message and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-chat-templates-loss/math.js'),
  },
};
