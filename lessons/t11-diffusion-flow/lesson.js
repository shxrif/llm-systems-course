// Lesson 11.2: diffusion and flow. Every fact comes from ./math.js; no number is typed here
// (tests/check-t11-diffusion-flow.mjs fails if one is).
import {
  story, quiz, say, FORMULA, EXPR, SCHED, TOY, EXAMPLE, GUIDE, LATENT, DDIM_SPEED, DDPM_FID, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, f3, f4, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const ddimAt = (n) => s.ddim.find((r) => r.passes === n), flowAt = (n) => s.flow.find((r) => r.passes === n);
const ps = (n) => `${fmtInt(n)} ${n < TOY.ddim[3] ? 'pass' : 'passes'}`;   // one pass, two passes
const [D50, D10, D4] = s.ddim, [, , F4] = s.flow;   // the step counts of TOY.ddim and TOY.flow, in order

const steps = [
  {
    short: 'The idea', chapter: 'problem', title: 'A picture made by removing noise',
    body: [
      `<p>An image model starts from random noise (a picture of pure static) and ends with a picture. The Hugging Face Diffusion Models Course says: "${say('hfStart')}" and "${say('hfEstimate')}"</p>`,
      `<p>Each of those steps is one <b>pass</b>: one run of a big network from input to output. So the number of steps is the main cost of an image, the way the number of tokens is the main cost of a text reply. This lesson follows how the steps work and what they cost.</p>`,
      `<p>We use one tiny example, not a real image model, and no GPU run. The "image" is one pixel, scaled to run from minus one (dark) to plus one (bright), the way the DDPM paper scales real pixels. In our data every pixel is exactly dark or exactly bright, half each. A good generator must end on dark or on bright, never between. We worked out the best possible network for this by hand, so every number below can be rerun in the Python cell.</p>`,
    ],
    callout: { kind: 'insight', text: 'A diffusion model makes a picture in many small passes, so steps are the cost to count.' },
    changes: [['+', 'start from noise']], metrics: chips('network passes', 'one pass per step', 'a picture'),
    scene: () => textCard('Generating by removing noise', [
      'start: pure noise',
      'each step: the network says what to remove',
      'remove a little, repeat',
      'end: a pixel that is dark or bright',
    ], 'noise in, picture out'),
  },
  {
    short: 'Adding noise', chapter: 'concept', title: 'The easy direction: mix in noise on a schedule',
    body: [
      `<p>Training starts with the easy direction. Take a clean picture and mix in noise (random numbers from a bell curve), a little more each step. The DDPM paper uses ${fmtInt(SCHED.T)} steps and lets the amount of noise added per step rise in a straight line from ${SCHED.beta1} to ${SCHED.betaT} (the <b>noise schedule</b>). The paper says: "${say('ddpmT')}"</p>`,
      `<p>You do not have to run the chain to get step <i>t</i>. The paper writes the noisy picture "${say('ddpmClosed')}": ${raw(FORMULA.forward)}. Here the "signal weight" is how much of the clean picture is left and the "noise weight" is how much noise is mixed in.</p>`,
      `<p>With the paper's schedule, after the last step the signal weight is ${f4(s.sqrtAbT)}: almost nothing of the picture is left, only noise. That is why generation can start from plain noise.</p>`,
    ],
    callout: { kind: 'tip', text: 'Any noise level can be made in one formula, so training never needs the chain.' },
    changes: [['+', 'a noise schedule']], metrics: chips('training data', 'one formula', `signal ${f4(s.sqrtAbT)}`),
    scene: () => tableCard('Weights along the schedule (our arithmetic)', [['step', 14, 'start'], ['signal', 250, 'end'], ['noise', 406, 'end']],
      s.rows.map((r) => [String(r.t), f4(r.signal), f4(r.noise)]), 'signal falls, noise rises', s.rows.length - 1),
  },
  {
    short: 'The network', chapter: 'concept', title: 'The network learns to guess the noise',
    body: [
      `<p>One training example: pick a clean picture, pick a step at random, mix in noise with the formula, and ask the network to guess the noise it was given (it also gets the step number). The score is the squared gap between the true noise and the guess. DDPM says: "${say('ddpmSimple')}": ${raw(FORMULA.loss)}.</p>`,
      `<p>Our toy shows what the best network can do. Take a bright pixel (clean value ${EXAMPLE.x0}) and noise of ${EXAMPLE.eps} at step ${EXAMPLE.t}. The noisy value is ${f4(s.ex.xt)}, from a signal weight of ${f4(s.ex.signal)} and a noise weight of ${f4(s.ex.noise)}. The best possible network guesses the noise as ${f4(s.ex.guess)}, off by ${f4(s.ex.off)} (our arithmetic).</p>`,
      `<p>Why off? A network that knew the pixel was bright would get exactly ${EXAMPLE.eps}. But at this step the noise is louder than the signal, so the pixel could have been dark or bright, and the network can only guess. The loss never reaches zero at middle steps. The network has to learn which clean pictures are likely, and that is what it uses in the next steps.</p>`,
    ],
    callout: { kind: 'insight', text: 'Guessing the noise is the same job as guessing the clean picture: knowing one gives the other.' },
    changes: [['+', 'one pass per training example']], metrics: chips('training', 'one pass', `off by ${f4(s.ex.off)} at best`),
    scene: () => tableCard('One training example (toy)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['clean value', String(EXAMPLE.x0)],
      ['true noise', String(EXAMPLE.eps)],
      ['noisy value', f4(s.ex.xt)],
      ['best guess', f4(s.ex.guess)],
    ], `off by ${f4(s.ex.off)}`, 3),
  },
  {
    short: 'Sampling', chapter: 'concept', title: 'Making a picture: one pass per step',
    body: [
      `<p>To make a picture, run it backwards. Start at the last step with pure noise. Ask the network for its noise guess, remove the share of noise that step added, add a small amount of fresh noise, and go down one step. The last step adds no fresh noise. The paper notes the sampler "resembles Langevin dynamics" (a way to sample by following a slope with random jitter).</p>`,
      `<p>That makes ${fmtInt(SCHED.T)} network passes for one picture. The paper reports a score called FID (it compares generated pictures with real ones; lower is better) of ${DDPM_FID} on CIFAR10, a set of small pictures: "${say('ddpmFid')}". That quality cost ${fmtInt(SCHED.T)} passes each.</p>`,
      `<p>In our toy, the same sampler with the perfect network, on ${fmtInt(TOY.runs)} starting noises: every run ends within ${TOY.near} of dark or bright (mean distance to the nearest real value ${f3(s.ddpm.dist)}, ${pct(s.ddpm.near)} within ${TOY.near}). It works, and it is slow: each pass waits for the one before.</p>`,
    ],
    callout: { kind: 'warn', text: 'Each step needs the result of the one before, so the passes for one picture cannot run side by side.' },
    changes: [['+', `${fmtInt(SCHED.T)} passes for one picture`]], metrics: chips('sampler', `${fmtInt(SCHED.T)} passes`, `FID ${DDPM_FID} (paper)`),
    scene: () => textCard('One DDPM step, repeated', [
      'noisy value in',
      'network: guess the noise',
      'remove part of it',
      'add a little fresh noise, step down',
    ], `${fmtInt(SCHED.T)} passes`),
  },
  {
    short: 'Fewer steps', chapter: 'concept', title: 'The same network in fewer steps',
    body: [
      `<p>The DDIM paper starts from the cost: "${say('ddimDrawback')}" Its fix keeps the training exactly as it was ("${say('ddimSame')}") and changes only the sampler: "${say('ddimDet')}"</p>`,
      `<p>The step: ${raw(FORMULA.ddimStep)}. It uses the network's guess of the clean value to jump straight to a less noisy level, skipping steps, and it adds no fresh noise. The same starting noise always gives the same picture. The paper reports ${DDIM_SPEED[0]}× to ${DDIM_SPEED[1]}× faster sampling in wall-clock time, and says "${say('ddimLinear')}".</p>`,
      `<p>Our toy, same ${fmtInt(TOY.runs)} starting noises: ${fmtInt(D50.passes)} passes (${times(s.cut50)} fewer: ${EXPR.passes}) still end within ${TOY.near} of dark or bright (${pct(D50.near)}). With ${fmtInt(D10.passes)} passes it is ${pct(D10.near)}, mean distance ${f3(D10.dist)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'The sampler is a choice made after training: the same network can run in many step counts.' },
    changes: [['-', `${fmtInt(SCHED.T)} passes → ${fmtInt(TOY.ddim[0])}`]], metrics: chips('sampler only', `${fmtInt(D50.passes)} passes`, `${pct(D50.near, 0)} good in the toy`),
    scene: () => barsCard('Passes for one picture', [
      { label: 'DDPM', v: SCHED.T, text: fmtInt(SCHED.T), color: COL.changed },
      { label: 'DDIM', v: D50.passes, text: fmtInt(D50.passes), color: COL.mixed },
      { label: 'DDIM, fewer', v: D10.passes, text: fmtInt(D10.passes), color: COL.hit },
    ], 'same network, fewer passes'),
  },
  {
    short: 'Too few', chapter: 'concept', title: 'Too few steps give the average',
    body: [
      `<p>Where does it break? Our toy, DDIM with fewer and fewer passes, ${fmtInt(TOY.runs)} runs each. Mean distance to the nearest real value (zero is perfect, one means "halfway between dark and bright"): ${s.ddim.map((r) => `${ps(r.passes)} ${f3(r.dist)}`).join('; ')}.</p>`,
      `<p>With one pass the picture lands almost exactly between dark and bright (mean distance ${f3(s.ddim1.dist)}; ${pct(s.ddim1.near)} of runs close to a real value). Why: from pure noise the network cannot know whether this noise belongs to a dark or a bright picture, so its best single answer is the average of the two. One big jump takes that answer. More passes let the early steps commit a little and the later ones sharpen.</p>`,
      `<p>Our reading for real images: the average of many possible pictures is a blur. Our toy network is perfect and a real one is not. The DDIM paper reports, for real networks: "${say('ddimTen')}" That figure is for their CIFAR10 and CelebA samples with the plain DDPM sampler. The same paper reports that DDIMs have "${say('ddimSuperior')}" when sampling is sped up.</p>`,
    ],
    callout: { kind: 'warn', text: 'A step count that is too low shows up as blur, not as a crash: compare pictures, not only speed.' },
    changes: [['~', 'fewer passes, blurrier result']], metrics: chips('sampler', `${fmtInt(s.ddim1.passes)} pass`, 'the average'),
    scene: () => barsCard('Mean distance to a real value (toy)', s.ddim.slice(1).map((r) => ({ label: `${fmtInt(r.passes)} ${r.passes === TOY.ddim[4] ? 'pass' : 'passes'}`, v: Math.max(r.dist, 0.02), text: f3(r.dist), color: r.dist < 0.1 ? COL.hit : COL.changed })), 'one pass gives gray'),
  },
  {
    short: 'Flow', chapter: 'concept', title: 'Flow matching: a straight path',
    body: [
      `<p>Flow matching changes the training target. Draw a straight line from a noise value to a data value. At time <i>t</i>, from zero to one, the point on the line is ${raw(FORMULA.flowPath)}. The network learns to predict that velocity (which way to move and how fast). The paper: "${say('fmRegress')}" and calls the method "${say('fmGoal')}".</p>`,
      `<p>To sample, start at time zero with noise and walk to time one in equal steps, moving each time by the velocity times the step size (the Euler method). There is no noise schedule to choose and no fresh noise during the walk. The paper's choice of path: "${say('fmStraight')}" ("OT" means optimal transport, the shortest-move rule.)</p>`,
      `<p>The paper claims: "${say('fmClaim')}" (their ImageNet experiments, their own models). Diffusion is one special choice of path in this frame; flow matching lets you pick others.</p>`,
    ],
    callout: { kind: 'insight', text: 'Diffusion predicts the noise on a curved path; flow predicts the velocity on a straight one.' },
    changes: [['+', 'velocity target']], metrics: chips('training target', 'velocity', 'a straight path'),
    scene: () => textCard('Flow matching', [
      'path: a straight line, noise to data',
      'network predicts the velocity',
      'sample: walk in equal steps',
      'no fresh noise on the way',
    ], 'a straight line'),
  },
  {
    short: 'Flow in the toy', chapter: 'concept', title: 'Flow and DDIM side by side in the toy',
    body: [
      `<p>Same ${fmtInt(TOY.runs)} starting noises, a perfect network for each method (worked out by hand), mean distance to the nearest real value: ${TOY.flow.map((n) => `${ps(n)}, DDIM ${f3(ddimAt(n).dist)} and flow ${f3(flowAt(n).dist)}`).join('; ')}.</p>`,
      `<p>At ${fmtInt(F4.passes)} passes flow is ${pct(F4.near)} within ${TOY.near}; DDIM is ${pct(D4.near)}. At one pass both give the average: flow lands exactly on it (mean distance ${f3(s.flow1.dist)}).</p>`,
      `<p>Read this with care. It is one pixel with a perfect network, so it shows the shape of the idea (our reading: a straight path is easier to follow in big steps) and not how real image models rank. Real models differ in their network, data and sampler, and we ran none. The papers' own claims are the quotes above.</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare two samplers at the same pass count, never at the same name.' },
    changes: [['~', 'straight path, bigger steps']], metrics: chips('toy', `${fmtInt(F4.passes)} passes`, `${pct(F4.near, 0)} vs ${pct(D4.near, 0)}`),
    scene: () => tableCard('Share within the toy\'s tolerance', [['passes', 14, 'start'], ['DDIM', 280, 'end'], ['flow', 406, 'end']],
      TOY.ddim.map((n) => [fmtInt(n), pct(ddimAt(n).near, 0), pct(flowAt(n).near, 0)]), 'flow gets closer in few steps', 2),
  },
  {
    short: 'Latent', chapter: 'concept', title: 'Work on a smaller grid',
    body: [
      `<p>Running the network on every pixel is expensive. The latent diffusion paper: "${say('ldmCost')}" and "${say('ldmPixels')}"</p>`,
      `<p>Their fix: "${say('ldmLatent')}". An <b>autoencoder</b> is a pair of networks: an encoder that squeezes a picture into a small grid (the <b>latent</b>) and a decoder that expands it back. Train it once, then run the whole diffusion on the small grid. The paper tried several downsampling factors; take ${LATENT.f}, one of them.</p>`,
      `<p>Our arithmetic for a ${LATENT.side}-pixel square picture: ${EXPR.latent}, so ${fmtInt(s.latent.positions)} grid positions instead of ${fmtInt(s.latent.pixels)} pixels, ${times(s.latent.cut)} fewer (${EXPR.cut}). The channels per position are not counted here. The decoder runs once at the end, not once per step (our reading of the method).</p>`,
    ],
    callout: { kind: 'insight', text: 'Latent diffusion keeps the step count and shrinks what each pass works on.' },
    changes: [['-', `${fmtInt(s.latent.pixels)} pixels → ${fmtInt(s.latent.positions)} positions`]], metrics: chips('denoiser input', `${times(s.latent.cut)} fewer positions`, 'a decoder at the end'),
    scene: () => tableCard('Pixels against latent grid (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['pixel side', fmtInt(LATENT.side)],
      ['grid side', fmtInt(s.latent.side)],
      ['pixel positions', fmtInt(s.latent.pixels)],
      ['grid positions', fmtInt(s.latent.positions)],
    ], `${times(s.latent.cut)} fewer`, 3),
  },
  {
    short: 'Prompts', chapter: 'concept', title: 'Prompts and guidance: a second pass per step',
    body: [
      `<p>A text prompt enters through <b>cross-attention</b> (lesson 11.1 shows how pictures become tokens; here, our reading, the denoiser's cross-attention layers let each grid position look at the prompt's tokens). The latent diffusion paper: "${say('ldmCross')}"</p>`,
      `<p>To make the picture follow the prompt more closely, classifier-free guidance trains one network both ways: "${say('cfgDef')}". It drops the prompt at random in training ("${say('cfgDrop')}"). At sampling it runs the network with and without the prompt and pushes the guess further in the direction the prompt adds: ${raw(FORMULA.guide)}, where w is the guidance strength.</p>`,
      `<p>The cost: the paper says "${say('cfgTwice')}". So ${EXPR.guided} passes against ${fmtInt(TOY.ddim[0])} without guidance. At ${fmtInt(SCHED.T)} steps it would be ${fmtInt(s.guidedT)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Guidance doubles the passes per step: count it when you plan time.' },
    changes: [['+', `${fmtInt(GUIDE.passesPerStep)} passes per step`]], metrics: chips('every step', `${fmtInt(GUIDE.passesPerStep)} passes`, 'follows the prompt'),
    scene: () => barsCard('Passes for one picture', [
      { label: 'DDPM', v: SCHED.T, text: fmtInt(SCHED.T), color: COL.mixed },
      { label: 'DDPM + guide', v: s.guidedT, text: fmtInt(s.guidedT), color: COL.changed },
      { label: 'DDIM', v: D50.passes, text: fmtInt(D50.passes), color: COL.mixed },
      { label: 'DDIM + guide', v: s.guided50, text: fmtInt(s.guided50), color: COL.changed },
    ], 'guidance doubles it'),
  },
  {
    short: 'The bill', chapter: 'result', title: 'What an image costs, in order',
    body: [
      `<p>The cost model is short: passes = steps times passes per step (${fmtInt(GUIDE.passesPerStep)} with guidance), and time = passes times the time of one pass on your hardware. We have no measured pass time for a real model here, so we give no seconds.</p>`,
      `<p>Compare it with text. A language model's pass adds one token, and each pass reads a growing cache. A diffusion pass works on the whole grid and the steps depend on each other, so you cannot run them side by side for one picture (our reading). The levers are the same in spirit as in text serving: fewer passes (a few-step sampler, ${times(s.cut10)} fewer at ${fmtInt(D10.passes)} passes in the toy, with the blur risk from step six), less work per pass (the latent grid), and no extra pass you do not need (guidance).</p>`,
      `<p><b>Research:</b> text can be made this way too. The LLaDA authors write: "${say('lladaView')}" They say they built a diffusion model instead: "${say('lladaHow')}" Their claim, not ours and not tested here: it shows that predicting the next token, left to right, is a choice and not the only way to make a language model. Our reading: the cost counting in this lesson then applies to text as well, as passes per reply.</p>`,
      `<p>Next: audio as tokens (lesson 11.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count the passes first: steps, times passes per step; then time one pass.' },
    changes: [['+', 'passes = steps × passes per step']], metrics: chips('whole picture', 'passes × one pass', 'a sharp picture'),
    scene: () => textCard('What an image costs', [
      'steps: fewer with a few-step sampler',
      'per step: one pass, two with guidance',
      'per pass: smaller on a latent grid',
      'too few steps give a blur',
    ], 'steps × passes'),
  },
];

export const lesson = {
  id: 't11-diffusion-flow', number: '11.2', track: 'Track 11: Beyond text', section: 'Lessons',
  title: 'Diffusion and flow',
  summary: 'How an image model turns noise into a picture one pass at a time, how the same network can run in fewer steps, what flow matching changes, and what the steps cost, shown on a one-pixel toy you can rerun.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '11.3 Audio as tokens', nextHref: '#/11.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Adding noise and learning to remove it', step: 2 },
    { text: 'Sampling in fewer steps, and where it breaks', step: 5 },
    { text: 'Flow matching: a straight path', step: 7 },
    { text: 'What a picture costs: latent grid, guidance', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t11-diffusion-flow.py', import.meta.url), 'The noise schedule, one training example, and five ways to turn noise into a one-pixel picture. Change the number of passes, the schedule or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t11-diffusion-flow/math.js'),
  },
};
