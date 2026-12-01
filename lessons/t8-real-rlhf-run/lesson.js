// Lesson 8.16: A real RLHF run. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-real-rlhf-run.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, ROLL, RANK, TRL, TRL_VERSION, SOURCES, CHECKED, WORK, DEEPER, f1, f2, f3, pct, times, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const code = (x) => `<code>${esc(x)}</code>`;
const chips = (term, number, watch) => ({ term: metric(term, 'the idea'), number: metric(number, 'the number'), watch: metric(watch, 'what to watch') });
const L = s.loose, Mi = s.middle, T = s.tight, m = s.mem, d = s.d;
const gbOf = (x) => `${f1(x.gb)} GB`;

const steps = [
  {
    short: 'One curve', chapter: 'problem', title: 'One curve can lie',
    body: [
      `<p>Lessons 8.13 and 8.14 gave the parts of an RLHF run: the PPO update and the KL leash. This lesson looks at the whole run. A <b>PPO run</b> for a chat model means this loop: the <b>policy</b> (the model being trained) writes replies, a <b>reward model</b> scores them, and PPO updates the policy. What do you put on the screen, what should the lines do, and what does it cost in memory?</p>`,
      `<p>The trap is the line everybody watches, the reward model score. It is also the one line the policy is paid to push up. Our toy shows it. It is lesson 8.14's policy with ${s.n} possible replies, one of which repeats praise that the reward model likes and a careful human does not. With a weak leash, the reward model score rises from ${f2(L.first.reward)} to ${f2(L.last.reward)}. A <b>held-out score</b>, a check the policy is not trained on, goes from ${f2(L.first.held)} to ${f2(L.last.held)}.</p>`,
      `<p>Our reading: a dashboard needs lines the policy is not paid to move. This lesson builds one in a toy, names the lines a real trainer logs, and then adds up the memory of a PPO run on Qwen3-8B. Nothing here ran on a GPU.</p>`,
    ],
    callout: { kind: 'warn', text: 'The reward line is the one the policy is paid to raise. A run that games it looks like a success on that line.' },
    changes: [['+', 'a held-out score beside the reward'], ['+', 'a memory sum before the run']], metrics: chips('reward can lie', `reward ${f2(L.last.reward)}, held ${f2(L.last.held)}`, 'a score not trained on'),
    scene: () => textCard('Weak leash, end of our toy run', [
      `reward model score: ${f2(L.first.reward)} to ${f2(L.last.reward)}`,
      `held-out score: ${f2(L.first.held)} to ${f2(L.last.held)}`,
      'the policy is paid for only one of them',
    ], 'one curve can lie'),
  },
  {
    short: 'Four networks', chapter: 'concept', title: 'Four networks in one run',
    body: [
      `<p>Our reading of the sources: a PPO run for a chat model holds four networks. The <b>policy</b> writes replies and is trained. The <b>reference</b> is a frozen copy of where the policy started; it is the yardstick for the KL leash (lesson 8.14). The <b>reward model</b> turns a prompt and a reply into one number. The <b>value network</b> predicts the future reward, and PPO uses it to compute advantages (lesson 8.12). Two are trained, two are frozen.</p>`,
      `<p>InstructGPT shows how they relate. The reward model is built like this: ${qt('igUnembed')} And the value network starts from it: ${qt('igValue')} So a reward model and a value network are the same body with a one-number head.</p>`,
      `<p>Libraries differ. Hugging Face TRL, tag ${TRL_VERSION}, takes a policy that is a ${qt('trlHead')} So there the value sits inside the policy and costs almost nothing extra. The InstructGPT authors chose a smaller reward model for cost: ${qt('igBigRm')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Two networks are trained and two are frozen, unless a design shares them. The sharing is where the memory goes.' },
    changes: [['+', 'policy, reference, reward model, value network'], ['~', 'value network starts as a copy of the reward model']], metrics: chips('four networks', 'two trained, two frozen', 'which ones you share'),
    scene: () => tableCard('The four networks of a PPO run', [['network', 14, 'start'], ['state', 190, 'start'], ['job', 280, 'start']], [
      ['policy', 'trained', 'writes replies'],
      ['value', 'trained', 'predicts reward'],
      ['reference', 'frozen', 'the KL yardstick'],
      ['reward model', 'frozen', 'scores replies'],
    ], 'four networks'),
  },
  {
    short: 'What it logs', chapter: 'concept', title: 'What a trainer logs',
    body: [
      `<p>TRL's PPO trainer (tag ${TRL_VERSION}) writes a set of numbers every step. Our reading of its code: ${code(CMD.logScores)} is the mean score from the reward model. ${code(CMD.logKl)} is the KL to the reference, summed over each reply, and ${code(CMD.logCoef)} is the current strength of the leash. ${code(CMD.logEntropy)} is an entropy estimate (step seven). ${code(CMD.logLen)} is the reply length.</p>`,
      `<p>The update step adds more. ${code(CMD.logApprox)} is a small estimate of how far the policy moved during the update, and ${code(CMD.logClip)} is the share of tokens the PPO clip held back (lesson 8.13). The Hugging Face reproduction defines it as ${qt('hfClipfrac')}. ${code(CMD.logVar)} says how well the value network predicts the returns.</p>`,
      `<p>The trainer also guards itself. If the mean KL goes below a small negative number, it warns: ${qt('trlNegative')}, and adds ${qt('trlPrecursor')}. An exact KL is never below zero, so a mean far below zero points to a bug. The warning itself names one cause: generation settings that are not set correctly. The config documents a ratio limit, ${qt('trlSkip')} Its default is ${f1(TRL.ratio)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Log the reward, the KL, the entropy, the clip fraction, the value error and the reply length. A reward alone is one witness.' },
    changes: [['+', 'six logs beside the reward'], ['+', 'two built-in guards: negative KL, high ratio']], metrics: chips('what is logged', 'reward, KL, entropy', 'your own held-out score'),
    scene: () => tableCard('Logged each step by TRL (our reading)', [['name', 14, 'start'], ['it tells you', 236, 'start']], [
      ['mean_scores', 'reward model score'],
      ['objective/kl', 'distance to reference'],
      ['objective/entropy', 'how spread out'],
      ['clipfrac', 'tokens the clip held'],
      ['var_explained', 'value network quality'],
    ], 'what is logged'),
  },
  {
    short: 'Toy dashboard', chapter: 'concept', title: 'Our toy dashboard',
    body: [
      `<p>We cannot run PPO on Qwen3-8B here, so we reuse lesson 8.14's toy: ${s.n} possible replies, a reward model that is right about five of them, and one reply that repeats praise. We train it for ${s.steps} steps with three fixed leash strengths, a weak one (${s.runs[0].beta}), a medium one (${s.runs[1].beta}) and a strong one (${s.runs[2].beta}). Each step we log four numbers: the reward model score, the held-out score (what a careful human would say), the KL to the reference, and the entropy.</p>`,
      `<p><b>Entropy</b> is a number for how spread out a choice is: high when many replies are likely, zero when one reply has all the probability. Here are the weak-leash rows: ${L.shown.map((x) => `step ${x.step}: reward ${f2(x.reward)}, held-out ${f2(x.held)}, KL ${f2(x.kl)}, entropy ${f2(x.entropy)}`).join('; ')}.</p>`,
      `<p>Everything comes from a deterministic loop with no random numbers. It is a toy: the numbers show behaviour, and they do not carry over to a real model.</p>`,
    ],
    callout: { kind: 'tip', text: 'The toy has one thing a real run lacks for free: the true score of every reply. A real run has to approximate it with held-out checks.' },
    changes: [['+', 'three runs, four logged numbers'], ['~', 'a held-out score stands in for the careful human']], metrics: chips('toy dashboard', `${s.runs.length} runs, ${s.steps} steps`, 'rows at the same steps'),
    scene: () => tableCard('Weak leash, logged at these steps', [['step', 14, 'start'], ['reward', 140, 'end'], ['held-out', 235, 'end'], ['KL', 320, 'end'], ['entropy', 406, 'end']],
      L.shown.map((x) => [String(x.step), f2(x.reward), f2(x.held), f2(x.kl), f2(x.entropy)]), 'toy dashboard'),
  },
  {
    short: 'Reward', chapter: 'concept', title: 'Reward: rising is not enough',
    body: [
      `<p>In the weak-leash run the reward model score climbs almost to the end. The held-out score does not. It peaked at ${f2(L.peak.held)} at step ${L.peak.step}, when the reward model said ${f2(L.peak.reward)}. By the end the reward model said ${f2(L.last.reward)}, up by ${f2(L.rewardAfterPeak)}, while the held-out score was ${f2(L.last.held)}, down by ${f2(-L.heldAfterPeak)}. The gap (${FORMULA.gap}) grew from ${f2(L.first.reward - L.first.held)} to ${f2(L.gap)}.</p>`,
      `<p>Even the medium leash gave a little back: its held-out score peaked at ${f2(Mi.peak.held)} at step ${Mi.peak.step} and settled at ${f2(Mi.last.held)}, while its reward ended at ${f2(Mi.last.reward)}. The strong leash barely moved: reward ${f2(T.last.reward)}, held-out ${f2(T.last.held)}.</p>`,
      `<p>Real runs use real checks. Llama 2's PPO stage did this: ${qt('llHeld')}. InstructGPT saw the same pattern from the other side, on public NLP tasks: ${qt('igLonger')}, on the smaller model they tested. Our reading: keep the checkpoint from the held-out peak, not the last one, and check held-out text by reading some of it.</p>`,
    ],
    callout: { kind: 'warn', text: 'Reward still rising while the held-out score falls is the signal. Keep the checkpoint from the held-out peak.' },
    changes: [['~', 'stop at the held-out peak'], ['+', 'the gap as a number to watch']], metrics: chips('reward and held-out', `gap ${f2(L.gap)} at the end`, 'held-out peak step'),
    scene: () => tableCard('Weak leash: peak against the end', [['', 14, 'start'], ['at the peak', 280, 'end'], ['at the end', 406, 'end']], [
      ['step', String(L.peak.step), String(L.last.step)],
      ['reward model', f2(L.peak.reward), f2(L.last.reward)],
      ['held-out', f2(L.peak.held), f2(L.last.held)],
      ['KL', f2(L.peak.kl), f2(L.last.kl)],
    ], 'reward is not enough'),
  },
  {
    short: 'KL', chapter: 'concept', title: 'KL: how far from the reference',
    body: [
      `<p>The KL is the second line to watch. In the weak-leash run it rose fast at first, then jumped: its fastest rise was ${f2(L.jump.d)} in one step, at step ${L.jump.step}, and it ended at ${f2(L.last.kl)}. With the medium leash it levelled at ${f2(Mi.last.kl)}, and with the strong leash it stayed at ${f2(T.last.kl)}. Our reading: a KL that is flat is a leash that holds, and a KL that is still climbing after the reward has levelled is a policy still moving.</p>`,
      `<p>What number is healthy? We found no primary source that gives one, so we give none. TRL lists the adaptive target with the default ${f1(TRL.target)}. That is a default setting, not evidence about health. The nearest thing to a guide is for the leash strength, not the KL level. InstructGPT, scoring its models with human ratings: ${qt('igKl')} Different models and tasks, so we only note the pattern: no leash and a very strong one both hurt.</p>`,
      `<p>The role of the KL term, from Ziegler et al.: ${qt('zRole')} And without it, a mock-sentiment run gave gibberish: ${qt('zGibberish')} A negative KL, as step three said, is a bug sign. One more bug to rule out: in an informal test, the Hugging Face reproduction found that a missing scaling of the logits by the sampling temperature mattered, because ${qt('hfTemp')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'There is no universal healthy KL. Watch its shape: flat, slow, or a jump. A jump is the alarm.' },
    changes: [['+', 'KL shape instead of a target number'], ['~', 'leash strength from held-out checks']], metrics: chips('KL', `weak ${f2(L.last.kl)}, medium ${f2(Mi.last.kl)}`, 'a jump, not a level'),
    scene: () => barsCard('KL at the end of the toy run', [
      { label: 'weak leash', v: L.last.kl, text: f2(L.last.kl), color: COL.changed },
      { label: 'medium leash', v: Mi.last.kl, text: f2(Mi.last.kl), color: COL.mixed },
      { label: 'strong leash', v: Math.max(T.last.kl, 0.001), text: f2(T.last.kl), color: COL.hit },
    ], 'watch the shape of KL'),
  },
  {
    short: 'Entropy', chapter: 'concept', title: 'Entropy: how spread out the policy is',
    body: [
      `<p>The third line is entropy, the spread of the policy's choice (defined in step four). In the weak-leash run it fell from ${f2(L.first.entropy)} to ${f2(L.minEntropy)}, and ${pct(L.last.share)} of the probability ended on the repeated-praise reply. A policy that has collapsed onto one reply cannot find its way back, because new batches contain almost nothing else (lesson 8.13).</p>`,
      `<p>But entropy has no fixed healthy direction. In the medium-leash run it went ${s.entropyUp ? 'up' : 'down'}, from ${f2(Mi.first.entropy)} to ${f2(Mi.last.entropy)}, because the reference put the most weight on a low-reward reply, and training moved weight to better ones. Our reading: a fall is a warning only when it comes with a rising gap and a KL jump. A fall alone is what learning looks like.</p>`,
      `<p>A detail of TRL's code: ${code(CMD.logEntropy)} sums the negative log probability of the sampled tokens over each reply, so it estimates the entropy of a whole reply. The per-token entropy of the policy is logged separately in the update step. Know which one your chart shows. An entropy bonus is no stand-in for the KL leash: the quote in step six says a run without the KL term gave gibberish even with an entropy bonus.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read entropy together with the gap and the KL. A fall by itself is learning; a fall with a jump is a collapse.' },
    changes: [['~', 'entropy read together with KL and the gap'], ['+', 'two kinds of entropy in one trainer']], metrics: chips('entropy', `weak ${f2(L.first.entropy)} to ${f2(L.minEntropy)}`, 'fall plus jump plus gap'),
    scene: () => tableCard('Entropy in the three toy runs', [['run', 14, 'start'], ['start', 250, 'end'], ['lowest', 330, 'end'], ['end', 406, 'end']],
      s.runs.map((r) => [r.name, f2(r.first.entropy), f2(r.minEntropy), f2(r.last.entropy)]), 'entropy has no fixed direction'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'PPO memory: where the bytes go',
    body: [
      `<p>Now the cost. Qwen3-8B's files hold ${fmtInt(m.psi)} parameters (the size of its saved BF16 weights, divided by the bytes of one number). Training one model with Adam needs more than its weights. The ZeRO paper counts it: ${qt('zeroHalf')}, then ${qt('zeroOpt')}, and ${qt('zeroK')}. (It says half precision; BF16 takes the same bytes.) Our arithmetic: ${FORMULA.state}, so ${EXPR.state} for the policy alone (lesson 3.3). The paper says why this matters: ${qt('zeroStates')}.</p>`,
      `<p>One H100 SXM card has ${f1(m.one / 1e9)} GB: NVIDIA's table lists ${qt('h100')} for the SXM and NVL cards. So the policy's training state alone does not fit on one card. A frozen copy needs only its weights: ${FORMULA.frozen}, so ${EXPR.frozen} for a reference. The output head is ${f1(m.headGb)} GB of that, and a reward model drops it for a one-number head (our assumption: no bias), as InstructGPT removed the final layer.</p>`,
      `<p>This is before activations, the rollout cache (step ten) and the leftovers: ${qt('zeroResidual')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Trained networks cost many bytes per parameter. Frozen ones cost two. Most of the memory bill comes from that gap.' },
    changes: [['+', 'bytes per parameter for a trained model'], ['+', 'bytes per parameter for a frozen one']], metrics: chips('trained vs frozen', `${m.zero.total} vs ${m.bf} bytes each`, `${f1(m.one / 1e9)} GB per H100`),
    scene: () => tableCard('Qwen3-8B, one network at a time', [['network', 14, 'start'], ['bytes per param', 270, 'end'], ['GB', 406, 'end']], [
      ['policy (trained)', String(m.zero.total), f1(m.stateGb)],
      ['reference (frozen)', String(m.bf), f1(m.psiGb * m.bf)],
      ['one H100 card', '', f1(m.one / 1e9)],
    ], 'where the bytes go'),
  },
  {
    short: 'Three designs', chapter: 'concept', title: 'Three ways to fit',
    body: [
      `<p>Our arithmetic for three designs, all on Qwen3-8B, before activations. <b>Four full copies</b>: ${d.four.parts.map((p) => `${p.label} ${gbOf(p)}`).join(' + ')} = ${gbOf(d.four)}, so at least ${d.four.cards} H100 cards.</p>`,
      `<p><b>A value head on the policy</b>, as in TRL ${TRL_VERSION}: ${d.head.parts.map((p) => `${p.label} ${gbOf(p)}`).join(' + ')} = ${gbOf(d.head)}, at least ${d.head.cards} cards. <b>An adapter on the policy</b> (lesson 8.7, rank ${RANK}, our choice) with the reference as the same model with the adapter off: ${d.lora.parts.map((p) => `${p.label} ${gbOf(p)}`).join(' + ')} = ${gbOf(d.lora)}, at least ${d.lora.cards} card. TRL supports both of these. Its docstring says: ${qt('trlRef')} We cost the reference as a full separate copy; the shared-layers option in that sentence would cut it, and we did not cost it. For an adapter model its code reads ${qt('trlPeft')}, and it switches the adapter off when the reference is needed.</p>`,
      `<p>Splitting the state across cards, as ZeRO does (lesson 6.5), changes the memory per card, not the total. Our reading: so the sum is the first number to compute, and the cheapest saving is not storing a network twice. The risk: a cheaper design changes the run, so check the held-out score again.</p>`,
    ],
    callout: { kind: 'tip', text: 'Add up the networks before you launch. Sharing the value head or the base weights saves more than any trick on one network.' },
    changes: [['-', 'a second full copy for the value network'], ['-', 'a second copy for the reference']], metrics: chips('three designs', `${f1(d.four.gb)} to ${f1(d.lora.gb)} GB`, 'held-out after each'),
    scene: () => barsCard('Weights and state, before activations', [
      { label: 'four copies', v: d.four.gb, text: gbOf(d.four), color: COL.changed },
      { label: 'value head', v: d.head.gb, text: gbOf(d.head), color: COL.mixed },
      { label: 'adapter', v: d.lora.gb, text: gbOf(d.lora), color: COL.hit },
    ], 'three ways to fit'),
  },
  {
    short: 'Generation', chapter: 'concept', title: 'Generation: the cache and the clock',
    body: [
      `<p>A PPO iteration writes a whole batch of replies before it trains. Writing replies keeps a cache of past keys and values for every token (lesson 5.7). For Qwen3-8B that is ${fmtInt(m.kvTok)} bytes per token in BF16. Llama 2 used a batch of ${s.llama.batch} replies per iteration. If a batch of that size held ${fmtInt(ROLL.tokens)} tokens each (our assumption), ${FORMULA.kv}: ${EXPR.kv}, which is ${f1(s.rollVsWeights)} times the weights. Our reading: so a batch is generated in pieces, and the cache is a separate line in your budget.</p>`,
      `<p>The clock matters too. Llama 2's PPO used FSDP, a way of splitting a model over cards. The paper says it was effective for forward and backward passes, ${qt('llSlow')} during generation, about ${s.llama.slow} times slower. The fix was ${qt('llConsolidate')}. Each iteration on the 70B model took about ${s.llama.seconds} seconds, and the runs lasted ${s.llama.itersLow} to ${s.llama.itersHigh} iterations. Our arithmetic: ${EXPR.hours}.</p>`,
      `<p>InstructGPT put the cost in compute: ${qt('igCompute')}, ${qt('igGpt3')}. Our arithmetic: ${EXPR.ratio} times the SFT compute, and ${pct(s.instruct.share, 1)} of the GPT-3 figure.</p>`,
    ],
    callout: { kind: 'warn', text: 'Generation can cost more than the training step it feeds. Time it on a short run before you budget the long one.' },
    changes: [['+', 'a cache budget for the whole batch'], ['~', 'weights moved once before generation']], metrics: chips('generation', `${f1(m.kvGb)} GB cache`, 'time per iteration'),
    scene: () => textCard('What a batch of replies costs', [
      `cache: ${EXPR.kv}`,
      `Llama 2, 70B: about ${s.llama.seconds} s per iteration`,
      `InstructGPT: ${EXPR.ratio} times the SFT compute`,
      'generation is its own budget line',
    ], 'generation has its own bill'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'A checklist, and what we could not show',
    body: [
      `<p>Our reading, from the toy and the sources. Before the run: add up the four networks and choose a design that fits with room for the cache. During the run: log the reward model score, the KL, the entropy, the clip fraction, the value error and the reply length, and a held-out score that the policy is not trained on. Alarm on the shape, not a level: the gap rising, the KL jumping, the entropy collapsing, the KL going negative. Keep the checkpoint from the held-out peak.</p>`,
      `<p>What we could not show here: a real run. The toy has ${s.n} replies and made-up scores, so its KL and entropy values mean nothing for a language model. We found no primary source for a healthy range of the KL, the entropy or the clip fraction, so we give none; the library defaults we quoted are settings. The memory sums are our arithmetic on saved sizes and the ZeRO paper's bytes per parameter. We did not measure memory on a GPU, and real runs add activations, buffers and fragmentation.</p>`,
      `<p>Next: DPO, which removes the reward model and the value network by comparing two answers directly (lesson 8.17), and, if you skipped it, reward hacking in detail (lesson 8.15, the lesson before this one).</p>`,
    ],
    callout: { kind: 'tip', text: 'Add up the memory first. Log lines the policy is not paid to move. Alarm on shapes. Keep the held-out peak.' },
    changes: [['+', 'a memory sum before launch'], ['+', 'a held-out score on the dashboard']], metrics: chips('a checklist', 'memory, logs, alarms', 'no healthy ranges quoted'),
    scene: () => textCard('Before and during a PPO run', [
      'add up the four networks first',
      'log reward, KL, entropy, clip, value error',
      'keep a held-out score of your own',
      'alarm on shapes: gap, KL jump, entropy collapse',
      'keep the held-out peak',
    ], 'the run checklist'),
  },
];

export const lesson = {
  id: 't8-real-rlhf-run', number: '8.16', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'A real RLHF run',
  summary: 'What to log in a PPO run for a chat model, what the reward, KL and entropy lines can and cannot tell you, and what the four networks cost in memory on Qwen3-8B: a small dashboard toy, the TRL logs, and three ways to fit.',
  minutes: 17, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.17 DPO', nextHref: '#/8.17/1',
  metrics: [{ key: 'term', label: 'Term' }, { key: 'number', label: 'Number' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Why the reward line alone can mislead', step: 5 },
    { text: 'What a trainer logs, and how KL and entropy behave', step: 3 },
    { text: 'What the four networks cost in memory', step: 8 },
    { text: 'Three ways to fit, and what generation costs', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-real-rlhf-run.py', import.meta.url), 'Trains the six-reply toy with three leash strengths and prints the dashboard rows, then adds up the memory of the four networks for three designs and the cache for a batch of replies. Change the leash strength, the adapter rank or the reply length and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-real-rlhf-run/math.js'),
  },
};
