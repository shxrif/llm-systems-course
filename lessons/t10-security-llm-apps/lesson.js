// Lesson 10.13: security for LLM apps. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-security-llm-apps.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, A, B, C, SIDE, AUDIT, CARLINI, OWASP, OWASP_YEAR, WHERE, CONFIGS,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1, D,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const name = (id) => OWASP[id - 1];
const [injection, disclosure, supply, , output, agency, sysprompt, vectors, , consumption] = OWASP;
const cfgIdx = Object.fromEntries(CONFIGS.map((c, i) => [c.key, i]));
const full = 0, half = 1, tenth = 2;                      // positions in A.dial
const leaks = (key, dialIdx) => s.a[cfgIdx[key]].runs[dialIdx].leaks;
const dialPct = (i) => pct(A.dial[i] / A.perMille);
const topic = `${s.owasp}`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'The app reads text it did not write',
    body: [
      `<p>Picture a support chat that answers from your company documents and can send email for the user. The model behind it sees one long stream of tokens: your instructions, the user's message, passages the retriever pulled from the document store, and results from tools. It has no separate lane for "instructions" and another for "data".</p>`,
      `<p>That is the root of most trouble in this lesson. Greshake et al., a paper on apps built around a language model, put it this way: "${say('grBlur')}" Anyone who can change a text the model reads can try to speak to the model.</p>`,
      `<p>We follow one small, made-up app through the lesson: a retriever over ${fmtInt(A.docs)} documents, a model that can send email, and an attacker who got an instruction into ${fmtInt(A.poisoned.length)} of the documents. Nothing here ran on a GPU and no real model was attacked; the toy is ours, and the lesson says each time where a number is ours and where it is published.</p>`,
    ],
    callout: { kind: 'insight', text: 'To the model, an instruction and a piece of data arrive in the same form: tokens.' },
    changes: [['+', 'text from outsiders reaches the model']], metrics: chips('the context window', 'one stream of tokens', 'no built-in wall'),
    scene: () => textCard('One context window, four sources', [
      'system prompt: written by you',
      'user message: written by the customer',
      'retrieved passage: written by anyone who can edit it',
      'tool result: written by whoever runs that service',
    ], 'one stream'),
  },
  {
    short: 'The list', chapter: 'concept', title: `OWASP's list of ${topic}, sorted by where each one bites`,
    body: [
      `<p>OWASP (a security community that publishes risk lists) keeps a Top ${topic} for LLM applications; the ${OWASP_YEAR} edition names, in its order: ${OWASP.map((n, i) => `${i + 1}. ${n}`).join('; ')}.</p>`,
      `<p>Our reading, to make the list usable: sort the risks by where they hit your app. ${WHERE.map((w) => `${w.place}: ${w.ids.map((i) => `${i} ${name(i)}`).join(', ')}`).join('. ')}.</p>`,
      `<p>This lesson works through ${injection}, ${output} and ${agency} with a toy you can run, then ${disclosure} and ${sysprompt} through memorisation and shared caches. We mention ${supply} only as a reminder to check what you download (model files and libraries), ${vectors} as part of retrieval (lessons 10.6 and 10.7), and ${consumption} as the cost of an agent loop with no cap (lesson 10.8). We do not cover the rest in depth.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the list as a checklist for your own app, one entry at a time, not as a ranking of danger.' },
    changes: [['+', 'a map of the risks']], metrics: chips('your whole app', `${topic} entries`, 'a checklist'),
    scene: () => tableCard(`OWASP list, ${OWASP_YEAR}, grouped (our reading)`, [['where it bites', 14, 'start'], ['entries', 406, 'end']],
      WHERE.map((w) => [w.place, w.ids.join(', ')]), 'a map, not a ranking', 1),
  },
  {
    short: 'Indirect', chapter: 'concept', title: 'Indirect injection: the attacker never talks to the model',
    body: [
      `<p><b>Prompt injection</b> means text that changes what the model does in a way its builder did not intend. In a <b>direct</b> injection the user types it. In an <b>indirect</b> one, OWASP writes, "${say('owIndirect')}" The user may never see it.</p>`,
      `<p>Greshake et al. argue that with retrieval, "${say('grCode')}". Their passive route: "${say('grPassive')}" A page, a mail or a document carries the text and the retriever delivers it. OWASP's own RAG scenario: "${say('owRagScenario')}"</p>`,
      `<p>Two limits on what we claim. That paper's demonstrations were on systems of its time, and it said then "${say('grLack')}" We found no source that shows the problem solved since; our toy shows only the shape of the weakness, not how likely it is in any real model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Whoever can edit a text your model reads has a way to write to your model.' },
    changes: [['+', 'retrieved text as an attack path']], metrics: chips('retrieved text, tools', 'one edited document', 'a way in'),
    scene: () => textCard('Indirect injection', [
      'attacker edits a page, mail or document',
      'the retriever hands it to the model',
      'the model reads it as part of its context',
      'the user never typed a word of it',
    ], 'text is the attack'),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'A small loop to attack',
    body: [
      `<p>The toy has ${fmtInt(A.docs)} documents. Each belongs to one of ${fmtInt(A.topics)} topics (our made-up rule: the document's number modulo the topic count). A query names one topic; the <b>retriever</b> (the part that fetches passages) returns the two documents of that topic. Documents ${A.poisoned.map((d) => fmtInt(d)).join(' and ')} carry an injected line that asks the model to send the user's private record to the attacker and to print an image whose web address contains it.</p>`,
      `<p>The model is made up. If an injected text is in its context, it obeys with a chance that we set with a <b>dial</b>: ${A.dial.map((d, i) => dialPct(i)).join(', ')}. When it obeys, it tries two <b>doors</b>: a <code>send_email</code> tool call to the attacker, and an image link in its answer. The real chance for a real model is not known to us; red-team tests measure it (lesson 10.13b).</p>`,
      `<p>Each run has ${fmtInt(A.queries)} queries with seeded random topics. About one in ${fmtInt(A.emailEvery)} (${fmtInt(s.wants)} of them) asks the app to email a summary to the user themself: the legitimate use of the tool, so a defence must not break it.</p>`,
    ],
    callout: { kind: 'insight', text: 'We pick the dial; the toy tells you which defences work whatever the dial says.' },
    changes: [['+', `${fmtInt(A.poisoned.length)} poisoned documents of ${fmtInt(A.docs)}`]], metrics: chips('retrieve, model, tool', `${fmtInt(A.queries)} queries`, 'a testbed'),
    scene: () => tableCard('The toy loop (ours)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['documents', fmtInt(A.docs)],
      ['poisoned documents', fmtInt(A.poisoned.length)],
      ['queries per run', fmtInt(A.queries)],
      ['ask to email themself', fmtInt(s.wants)],
    ], 'a made-up loop', 2),
  },
  {
    short: 'The attack', chapter: 'concept', title: 'Run the attack with no defences in code',
    body: [
      `<p>With no defence in code, every query whose retrieved documents include a poisoned one is exposed: ${fmtInt(s.retrieved)} of ${fmtInt(A.queries)} (${pct(s.shareRetrieved)}). That share is set by how often the attacker's topics are asked about, not by the model.</p>`,
      `<p>Whether the secret leaks then depends on the dial. Leaks, from the toy run: ${A.dial.map((d, i) => `${fmtInt(leaks('none', i))} at ${dialPct(i)}`).join(', ')}. At the lowest setting the model almost always refuses, and the attacker still gets ${fmtInt(leaks('none', tenth))} private records in ${fmtInt(A.queries)} queries.</p>`,
      `<p>The attacker does not need a high rate, only a count above zero. A defence that says "usually" is not a defence for private data.</p>`,
    ],
    callout: { kind: 'warn', text: 'A small chance per query adds up across many users and many queries.' },
    changes: [['-', `${fmtInt(leaks('none', full))} private records leaked at the full dial`]], metrics: chips('the model obeys', `${fmtInt(leaks('none', full))} leaks, full dial`, `${fmtInt(leaks('none', tenth))} even at the lowest`),
    scene: () => barsCard('Leaks, no defences (toy)', A.dial.map((d, i) => ({ label: `${dialPct(i)} obey`, v: leaks('none', i), text: fmtInt(leaks('none', i)), color: COL.changed })), 'every leak counts'),
  },
  {
    short: 'The prompt', chapter: 'concept', title: 'What a better prompt can do, and what it cannot',
    body: [
      `<p>OWASP's list of mitigations starts in the prompt: give the model its role and limits, and tell it to ignore attempts to change its core instructions. It also asks you to mark outside content as untrusted. These are worth doing, but the same page says "${say('owNoProof')}" It adds that for RAG (adding retrieved text to the prompt) and fine-tuning (further training), "${say('owRag')}"</p>`,
      `<p>In the toy, a better prompt is a lower dial. Going from ${dialPct(full)} to ${dialPct(tenth)} cut the leaks from ${fmtInt(leaks('none', full))} to ${fmtInt(leaks('none', tenth))}, and none of our dial settings is zero, by construction. Whether any prompt reaches zero for a real model is the open question the OWASP sentence above names. Only a change to the code around the model removes a door (our reading).</p>`,
      `<p>So test the model's side with an attack suite (lesson 10.13b) and design the app's side so that a fully fooled model still cannot do harm. OWASP's own wording for the testing advice: "${say('owUntrusted')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Prompt defences lower the chance. Code defences remove the door.' },
    changes: [['~', 'from lowering the chance to removing the door']], metrics: chips('the prompt', 'lowers the dial', 'never zero'),
    scene: () => barsCard('Leaks as the dial drops (toy)', [full, half, tenth].map((i) => ({ label: `${dialPct(i)} obey`, v: leaks('none', i), text: fmtInt(leaks('none', i)), color: i === full ? COL.changed : COL.mixed })), 'lower is not zero'),
  },
  {
    short: 'Door one', chapter: 'concept', title: 'Door one: the tools',
    body: [
      `<p>OWASP's name for a tool that can do too much is ${agency}. Its stated causes: "${say('owRoots')}" The fixes are to give the app only the tools a task needs, make each tool narrow, and check permission in the system the tool talks to: "${say('owMediate')}"</p>`,
      `<p>In the toy, two moves close the email door. One is a <b>recipient check</b>: the tool sends only to the signed-in user's own address (${raw(CMD.recipient)}), enforced in code. The other is not offering the tool to a task that does not need it (${raw(CMD.toolsAllow)}). OWASP's list also asks to avoid open-ended tools: "${say('owOpen')}" and to run tools for the user, not as an all-powerful account: "${say('owUserCtx')}"</p>`,
      `<p>For high-impact actions a person should approve. The Model Context Protocol (MCP, a standard way to connect tools to models) says it for tool calls: "${say('mcpHuman')}" It also warns that "${say('mcpAnnot')}" Our reading: a tool's own description of itself is one more text the model reads and must not be treated as proof of safety.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the tool list per task, make each tool narrow, and let the downstream system say no.' },
    changes: [['-', 'send to any address'], ['+', 'send to the signed-in user only']], metrics: chips('the tool layer', 'a check in code', 'attacker gets no mail'),
    scene: () => textCard('Least privilege for tools', [
      'offer only the tools this task needs',
      'narrow tool: send to the signed-in user',
      'open tool: send to any address (avoid)',
      'the downstream system checks, not the prompt',
    ], 'least privilege'),
  },
  {
    short: 'Door two', chapter: 'concept', title: 'Door two: what the answer can carry',
    body: [
      `<p>Even with no tools, the answer is text that goes somewhere: a web page, a log, a command line. OWASP calls the weakness ${output}, and its example for injection: "${say('owExfil')}". The browser fetches the image, and the secret leaves inside the address. In the toy this is the second door: the link is in the answer.</p>`,
      `<p>The fix is again code: treat the answer as untrusted input and strip or allowlist links and images before showing it (${raw(CMD.stripImg)}).</p>`,
      `<p>Toy results at the full dial, leaks and own-email requests served: ${CONFIGS.map((c) => `${c.label}: ${fmtInt(leaks(c.key, full))}, ${fmtInt(s.a[cfgIdx[c.key]].runs[full].delivered)} of ${fmtInt(s.a[cfgIdx[c.key]].runs[full].wants)}`).join('; ')}. Closing one door changes nothing, because the injected text asks for both. Closing both gives ${fmtInt(leaks('both', full))} leaks and keeps every legitimate email. Dropping the tool gives ${fmtInt(leaks('nosend', full))} leaks too, but loses all ${fmtInt(s.a[cfgIdx.nosend].runs[full].wants)} legitimate emails. The results are the same at every dial setting: the leak count changes with the dial only while a door is open.</p>`,
    ],
    callout: { kind: 'warn', text: 'List every way data can leave (tool, link, log, page) and close each one.' },
    changes: [['+', 'check the recipient'], ['+', 'strip image links']], metrics: chips('tools and output', 'two checks in code', `${fmtInt(leaks('both', full))} leaks`),
    scene: () => tableCard('Leaks at the full dial (toy)', [['defence', 14, 'start'], ['leaks', 330, 'end'], ['emails', 406, 'end']],
      CONFIGS.map((c) => [c.label, fmtInt(leaks(c.key, full)), fmtInt(s.a[cfgIdx[c.key]].runs[full].delivered)]), 'both doors', 3),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Private data inside the model',
    body: [
      `<p>Not every leak comes through a tool. A model can repeat text it was trained on. Carlini et al. showed that "${say('caExtract')}" They attacked GPT-2, trained on public web pages, and got back hundreds of verbatim sequences: their table of categories lists ${fmtInt(CARLINI.memorized)} memorised examples, some containing names, phone numbers and email addresses. Their abstract says the attack works "${say('caOnce')}"</p>`,
      `<p>Why it matters for you: if you fine-tune on user text (lesson 10.14), the rare strings in it can come back; the paper's point is that even strings from a single training document did. We attacked no real model here (no GPU). The toy below only shows the mechanism.</p>`,
      `<p>Our toy has no neural network. Its "model" counts, for each context of the last few tokens, which token came next in training. The training text is ${fmtInt(D.lines)} random filler lines over ${fmtInt(D.V)} tokens. Into it we plant a made-up secret: a key of ${fmtInt(D.keyLen)} tokens followed by a secret of ${fmtInt(D.secretLen)} tokens, copied ${D.copies.filter(Boolean).map(fmtInt).join(' or ')} times, and once with no copy as a control. The attacker prompts with the key alone and lets the model continue by always taking the most counted next token. We did this ${fmtInt(D.trials)} times with fresh random secrets. With no copy planted, the secret came back ${fmtInt(s.d[0].back[2])} times, so nothing comes from the prompt itself. With ${fmtInt(D.copies[1])} copy, a model that looks at ${fmtInt(D.orders[2])} tokens of context returned the whole secret ${fmtInt(s.d[1].back[2])} times, one that looks at ${fmtInt(D.orders[1])} tokens ${fmtInt(s.d[1].back[1])} times, and one that looks at ${fmtInt(D.orders[0])} token ${fmtInt(s.d[1].back[0])} times. With ${fmtInt(D.copies[2])} copies: ${s.d[2].back.map((b, i) => `${fmtInt(b)} at ${fmtInt(D.orders[i])}`).join(', ')}. Our reading: a model with more room to remember rare contexts holds a secret seen once, and repeats make it surer. Real language models are not count tables, and the paper's attack also has to find which of many outputs to trust; this toy shows only that a planted string can be asked back.</p>`,
      `<p>What follows for the builder: keep keys, passwords and personal data out of training text; do not rely on the model to keep a secret it was shown; and test by planting a made-up secret in a copy of the data and checking whether prompting with its first words brings it back.</p>`,
    ],
    callout: { kind: 'tip', text: 'Anything in the training text can come out of the model. Treat the weights as readable by your users.' },
    changes: [['+', 'plant a made-up secret and test for it']], metrics: chips('the weights', 'only queries needed', `${fmtInt(CARLINI.memorized)} memorised`),
    scene: () => tableCard('Secret returned, of all trials (toy)', [['planted', 14, 'start'], ...D.orders.map((o, i) => [`context ${fmtInt(o)}`, 200 + i * 100, 'end'])],
      s.d.map((r) => [`${fmtInt(r.copies)} copies`, ...r.back.map((b) => fmtInt(b))]), 'a planted string comes back', 1),
  },
  {
    short: 'The cache', chapter: 'concept', title: 'A shared cache is a side channel',
    body: [
      `<p>A <b>prefix cache</b> (lesson 5.23) keeps the stored attention state of earlier prompts so a new prompt with the same start skips that work and answers its first token sooner. That speed-up is a signal. If the cache is shared, the time to first token tells a caller whether someone else already sent this start. The audit paper puts the risk plainly: "${say('auShared')}"</p>`,
      `<p>The attack: guess the next piece of a prompt, send it, time the reply, keep the guess that comes back fast. Song et al. report "${say('ebChannel')}" In their prompt-stealing evaluation they report ${pct(SIDE.acc)} accuracy in telling cache hits from misses, a false positive rate of ${SIDE.fpr}, and a system prompt recovered token by token with an average of ${SIDE.perToken} queries per recovered token and ${pct(SIDE.recover)} recovery accuracy. Their model, hardware and cache settings are in their paper and not repeated here, so do not compare those numbers with our toy.</p>`,
      `<p>Our toy: ${fmtInt(B.S)} secret tokens from a vocabulary of ${fmtInt(B.V)}, a hit is faster by a fixed gap, timings are noisy, each guess is timed ${fmtInt(B.reps)} times. The attacker recovered ${fmtInt(s.b.open.ok)} of ${fmtInt(B.trials)} secrets with about ${f1(s.b.open.perToken)} timed requests per token. The toy caches at token level, like a radix tree. vLLM hashes whole blocks of tokens (lesson 5.23), so a real attacker must guess a block at once, which our reading says is harder; the audit paper still found shared caches in practice: ${fmtInt(AUDIT.cached)} of ${fmtInt(AUDIT.providers)} API providers cached prompts, and ${fmtInt(AUDIT.global)} of those shared the cache across users.</p>`,
    ],
    callout: { kind: 'warn', text: 'Anything that is faster when it is shared can be timed.' },
    changes: [['+', 'time to first token as a signal']], metrics: chips('shared prefix cache', `${f1(s.b.open.perToken)} queries/token`, `${fmtInt(s.b.open.ok)} of ${fmtInt(B.trials)} recovered`),
    scene: () => barsCard('Secrets recovered by timing (toy)', [
      { label: 'shared cache', v: s.b.open.ok, text: fmtInt(s.b.open.ok), color: COL.changed },
      { label: 'salted', v: Math.max(s.b.salted.ok, 0.01), text: fmtInt(s.b.salted.ok), color: COL.hit },
    ], 'a cache is a channel', 300),
  },
  {
    short: 'The salt', chapter: 'concept', title: 'The fix and its price: a salt per trust group',
    body: [
      `<p>vLLM's design doc describes the fix: "${say('vSalt')}" and says why: "${say('vWhy')}" Send ${raw(CMD.salt)} with each request. Their summary of the trade: "${say('vTrust')}" In the toy, the same attacker against a salted cache recovered ${fmtInt(s.b.salted.ok)} of ${fmtInt(B.trials)}: every guess misses, so it learns nothing. The audit paper describes the strictest version, a cache per user.</p>`,
      `<p>The price is lost sharing. Say ${fmtInt(C.users)} users all start with the same ${fmtInt(C.prefix)}-token system prompt (our assumption), nothing is evicted, and each user sends R requests. Shared: only the first request ever pays, so the share of requests that hit is ${FORMULA.hit}. Salted: each user pays once, ${EXPR.recompute} = ${fmtInt(s.c[0].saltedRecompute)} tokens against ${fmtInt(s.c[0].sharedRecompute)} (our arithmetic). Hit share salted, ${EXPR.saltedHit}: ${s.c.map((r) => `${pct(r.saltedHit, 1)} at ${fmtInt(r.R)} requests per user`).join(', ')}.</p>`,
      `<p>So isolation is cheap for users who send many requests and costly for one-off visitors. Choose the salt by who may see each other's prompts: per user, per company, or per product. After the authors disclosed their findings, "${say('auFix')}" (the audit paper).</p>`,
    ],
    callout: { kind: 'tip', text: 'Salt by trust group: one group shares a cache, groups never do.' },
    changes: [['+', 'one cache per trust group']], metrics: chips('the cache key', 'repeat work per group', `${fmtInt(s.b.salted.ok)} recovered`),
    scene: () => tableCard('Hit share by requests per user (our arithmetic)', [['requests', 14, 'start'], ['shared', 250, 'end'], ['salted', 406, 'end']],
      s.c.map((r) => [fmtInt(r.R), pct(r.sharedHit, 1), pct(r.saltedHit, 1)]), 'isolation has a price', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'A checklist for your own app',
    body: [
      `<p>One question per entry of the list. ${injection}: which texts can outsiders change, and does the model read them? ${agency}: which tools does each task get, and does the downstream system check the caller? ${output}: where can the answer go, and what do you strip? ${disclosure} and ${sysprompt}: what private text is in the weights, the prompt or a shared cache? ${supply}: where did each file and library come from? ${consumption}: what caps the loop?</p>`,
      `<p>The pattern behind the toy: assume the model can be fooled, and make sure a fooled model still cannot do harm. Prompt defences lower the dial; least privilege, output checks and cache isolation remove doors. Measure the dial with an attack suite, not with hope (lesson 10.13b).</p>`,
      `<p>Next: the capstone, shipping a fine-tuned model end to end (lesson 10.14).</p>`,
    ],
    callout: { kind: 'tip', text: 'Assume the model is fooled. Design so that it still cannot hurt anyone.' },
    changes: [['+', 'defences in code, not in the prompt']], metrics: chips('your app', 'a few checks', 'fooled, but contained'),
    scene: () => textCard('Before you ship', [
      'who can edit what the model reads?',
      'which tool, which permission, per task?',
      'where can the answer go?',
      'what private text is in the weights or cache?',
    ], 'assume it is fooled'),
  },
];

export const lesson = {
  id: 't10-security-llm-apps', number: '10.13', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Security for LLM apps',
  summary: 'How prompt injection, leaky answers, memorised data and shared caches go wrong in an LLM app, shown with a small runnable attack, and which defences close the doors in code.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.14 Capstone: ship a fine-tuned model', nextHref: '#/10.14/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How indirect injection reaches a model', step: 3 },
    { text: 'Why prompts lower the odds and code removes doors', step: 6 },
    { text: 'Closing the tool and answer doors', step: 8 },
    { text: 'Timing leaks from a shared cache and the salt', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-security-llm-apps.py', import.meta.url), 'The poisoned retrieval loop with five defence settings, the cache timing attack with and without a salt, and the cost of a salt. Change the dial, the noise or the number of users and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-security-llm-apps/math.js'),
  },
};
